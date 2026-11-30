"""Trin 1: fælles bevoksningstabel for Holstebro og Aarhus.

Læser (ændres ikke):
    02data/processed/*.json, *.geojson    Holstebro-polygoner med "stands"
    02data/processed/Aarhus_skov.geojson  Aarhus' skovkort

Skriver:
    02data/interim/bevoksninger.gpkg      én række pr. bevoksning (polygon)
    02data/interim/bevoksning_arter.csv   én række pr. art i en bevoksning

Kolonner i bevoksninger.gpkg:
    bevoksning_id   unikt id, fx "holstebro|Ryde plantage|1f" eller "aarhus|127d"
    kommune         "holstebro" eller "aarhus"
    omraade         polygonfilens navn (Holstebro) eller "aarhus"; bruges af omraader.yaml
    plantage        Holstebro: plantagen (= omraade). Aarhus: afdelingen, fx "afd137"
    litra           litraens kode, fx "3d" eller "137e" (dublet i samme fil: "2c_1")
    art_hoved       artsgruppen med størst andel
    art_<gruppe>    andel 0-1 for hver artsgruppe (summer til 1)
    hoejde_m        højde, vægtet med blandingsandel
    diameter_cm     diameter, vægtet med blandingsandel
    aargang         plantningsår, vægtet med blandingsandel
    vedmasse_m3ha   kun Aarhus (målt); tom for Holstebro
    v_kilde         "målt" eller tom. s02 tilføjer "app" for Holstebro.
    areal_ha        polygonens areal

Områder under "udeluk" og bevoksninger under "bevoksninger_udeluk" i
01configs/omraader.yaml kommer ikke med.

Kør med ▷ i VS Code, eller fra projektmappen:  python -m src.pipeline.s01_bevoksninger
"""

import ast
import json
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import make_valid
from shapely.geometry import shape

import sys
from pathlib import Path

# Gør det muligt også at køre filen direkte (▷ i VS Code), ikke kun med python -m
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import omraader, paths
from src.arter import AARHUS, ARTSGRUPPER, HOLSTEBRO

CRS = "EPSG:25832"


# ------------------------------------------------------------------ hjælpere
def num(value):
    """Tal fra felter, der kan være tal, tekst eller tomme. Ugyldigt eller <= 0 -> NaN."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return np.nan
    return x if x > 0 else np.nan


def parse_list(value):
    """stands/section er gemt som liste, JSON-tekst eller Python-tekst afhængigt af filen."""
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(value)
        except (ValueError, SyntaxError):
            continue
    raise ValueError(f"Kan ikke læse: {str(value)[:80]}")


def polygonal(geom):
    """Gør geometrien gyldig og behold kun polygondele (punkter/linjer -> None)."""
    if geom is None or geom.is_empty:
        return None
    geom = make_valid(geom) if not geom.is_valid else geom
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    parts = [g for g in getattr(geom, "geoms", []) if g.geom_type in ("Polygon", "MultiPolygon")]
    return gpd.GeoSeries(parts).union_all() if parts else None


def weighted(values, weights):
    """Vægtet gennemsnit, hvor manglende værdier springes over."""
    v, w = np.asarray(values, float), np.asarray(weights, float)
    ok = ~np.isnan(v) & (w > 0)
    return float(np.average(v[ok], weights=w[ok])) if ok.any() else np.nan


def summarize(bev_id, komp):
    """Saml artskomponenter (liste af dicts) til én række pr. bevoksning."""
    k = pd.DataFrame(komp)
    andel = k.groupby("art")["mix"].sum()
    andel = andel / andel.sum()
    row = {
        "bevoksning_id": bev_id,
        "art_hoved": andel.idxmax(),
        "hoejde_m": weighted(k["hoejde_m"], k["mix"]),
        "diameter_cm": weighted(k["diameter_cm"], k["mix"]),
        "aargang": weighted(k["aargang"], k["mix"]),
    }
    for g in ARTSGRUPPER:
        row[f"art_{g}"] = float(andel.get(g, 0.0))
    return row


# ------------------------------------------------------------------ Holstebro
def load_holstebro(polygon_dir, unknown):
    rows, comps, seen = [], [], {}
    files = sorted(polygon_dir.glob("*.json")) + sorted(polygon_dir.glob("*.geojson"))
    files = [f for f in files if f.resolve() != paths.AARHUS_FILE.resolve()]

    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        crs = (data.get("crs") or {}).get("properties", {}).get("name", "")
        if crs and "25832" not in crs:
            raise ValueError(f"{path.name}: forventede EPSG:25832, fik {crs}")
        omraade = path.stem

        for feat in data.get("features", []):
            p = feat["properties"]
            geom = polygonal(shape(feat["geometry"])) if feat.get("geometry") else None
            if geom is None:
                continue
            section = parse_list(p.get("section"))
            litra = ''.join(map(str, section)) or str(p.get('id'))
            key = f"holstebro|{omraade}|{litra}"
            seen[key] = seen.get(key, 0) + 1
            n = seen[key] - 1             # >0: samme afdeling/litra flere gange i én fil
            bev_id = f"{key}|{n}" if n else key
            litra = f"{litra}_{n}" if n else litra

            komp = []
            for s in parse_list(p.get("stands")):
                sp = s.get("species")
                if sp not in HOLSTEBRO:
                    unknown[("holstebro", sp)] = unknown.get(("holstebro", sp), 0) + 1
                    continue
                art = HOLSTEBRO[sp]
                mix = num(s.get("mix"))
                if art is None or np.isnan(mix):
                    continue
                komp.append({
                    "bevoksning_id": bev_id, "art": art, "species_raw": sp, "mix": mix,
                    "hoejde_m": num(s.get("height")), "diameter_cm": num(s.get("diameter")),
                    "aargang": num(s.get("year")), "stamtal_raw": num(s.get("treeCount")),
                    "vurdering": s.get("assessmentMethod"),
                })
            if not komp:
                continue      # bryn, vej, mose, sø osv.

            comps += komp
            row = summarize(bev_id, komp)
            row.update(kommune="holstebro", omraade=omraade, plantage=omraade, litra=litra,
                       vedmasse_m3ha=np.nan,
                       v_kilde=None, kilde_id=p.get("id"), geometry=geom)
            rows.append(row)

    return rows, comps


# ------------------------------------------------------------------ Aarhus
def load_aarhus(path, unknown):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        g = gpd.read_file(path)
    g = g.to_crs(CRS)
    g["geometry"] = g.geometry.apply(polygonal)
    g = g[g.geometry.notna()].copy()
    for c in ["højde", "diameter", "vedmasse", "årgang"]:
        g[c] = g[c].apply(num)

    for code in set(g["anvendelse"]) - set(AARHUS):
        unknown[("aarhus", code)] = int((g["anvendelse"] == code).sum())
    g["art"] = g["anvendelse"].map(AARHUS)
    g = g[g["art"].notna() & g["højde"].notna()]

    # Samme afdeling+litra kan være delt i flere polygoner, der hver har
    # bevoksningens samlede vedmasse. Slå dem sammen, så arealet bliver rigtigt.
    keys = ["afdeling", "litra"]
    uens = g.groupby(keys)[["vedmasse", "højde", "anvendelse"]].nunique(dropna=False).max(axis=1)
    if (uens > 1).any():
        print(f"  Advarsel: {int((uens > 1).sum())} afdeling+litra har forskellige værdier "
              "i deres dele; første værdi bruges.")
    g = g.dissolve(by=keys, aggfunc="first").reset_index()

    rows, comps = [], []
    for r in g.itertuples():
        bev_id = f"aarhus|{r.afdeling}{r.litra}"
        komp = [{"bevoksning_id": bev_id, "art": r.art, "species_raw": r.anvendelse, "mix": 100.0,
                 "hoejde_m": r.højde, "diameter_cm": r.diameter, "aargang": r.årgang,
                 "stamtal_raw": np.nan, "vurdering": None}]
        comps += komp
        areal_ha = r.geometry.area / 10_000
        v_ha = r.vedmasse / areal_ha if not np.isnan(r.vedmasse) else np.nan   # felt = m³ i alt
        row = summarize(bev_id, komp)
        row.update(kommune="aarhus", omraade="aarhus", plantage=f"afd{r.afdeling}",
                   litra=f"{r.afdeling}{r.litra}", vedmasse_m3ha=v_ha,
                   v_kilde="målt" if not np.isnan(v_ha) else None,
                   kilde_id=str(r.afdeling) + str(r.litra), geometry=r.geometry)
        rows.append(row)
    return rows, comps


# ------------------------------------------------------------------ main
def main():
    unknown = {}
    print("Læser Holstebro ...")
    h_rows, h_comps = load_holstebro(paths.POLYGON_DIR, unknown)
    print("Læser Aarhus ...")
    a_rows, a_comps = load_aarhus(paths.AARHUS_FILE, unknown)

    bev = gpd.GeoDataFrame(h_rows + a_rows, geometry="geometry", crs=CRS)
    bev["areal_ha"] = bev.area / 10_000
    cols = (["bevoksning_id", "kommune", "omraade", "plantage", "litra", "art_hoved"]
            + [f"art_{g}" for g in ARTSGRUPPER]
            + ["hoejde_m", "diameter_cm", "aargang", "vedmasse_m3ha", "v_kilde",
               "areal_ha", "kilde_id", "geometry"])
    bev = bev[cols]

    if bev["bevoksning_id"].duplicated().any():
        raise ValueError("bevoksning_id er ikke unik")

    arter = pd.DataFrame(h_comps + a_comps)

    # områder og bevoksninger fra 01configs/omraader.yaml
    cfg = omraader.load()
    fundet = set(bev["omraade"])
    nye = fundet - cfg["med"] - cfg["udeluk"]
    if nye:
        print(f"Advarsel: nye områder, der ikke står i omraader.yaml (tages med): {sorted(nye)}")
    forsvundet = (cfg["med"] | cfg["udeluk"]) - fundet
    if forsvundet:
        print(f"Advarsel: står i omraader.yaml, men findes ikke i data: {sorted(forsvundet)}")
    ukendte_bev = cfg["bevoksninger_udeluk"] - set(bev["bevoksning_id"])
    if ukendte_bev:
        print(f"Advarsel: bevoksninger_udeluk findes ikke: {sorted(ukendte_bev)}")
    drop = bev["omraade"].isin(cfg["udeluk"]) | bev["bevoksning_id"].isin(cfg["bevoksninger_udeluk"])
    if drop.any():
        print(f"Udelukket via omraader.yaml: {int(drop.sum())} bevoksninger "
              f"({', '.join(sorted(bev.loc[drop, 'omraade'].unique()))})")
    bev = bev[~drop].reset_index(drop=True)
    arter = arter[arter["bevoksning_id"].isin(bev["bevoksning_id"])].reset_index(drop=True)

    paths.INTERIM.mkdir(parents=True, exist_ok=True)
    bev.to_file(paths.BEVOKSNINGER, layer="bevoksninger", driver="GPKG", mode="w")
    arter.to_csv(paths.BEVOKSNING_ARTER, index=False, encoding="utf-8")

    # ---- rapport ----
    print()
    if unknown:
        print("Ukendte artskoder (sprunget over, tilføj dem i src/arter.py):")
        for (kommune, code), n in sorted(unknown.items(), key=lambda x: -x[1]):
            print(f"  {kommune:9s} {code!s:25s} {n}")
        print()
    print(bev.groupby("kommune").agg(
        bevoksninger=("bevoksning_id", "size"),
        areal_ha=("areal_ha", "sum"),
        med_hoejde=("hoejde_m", "count"),
        med_diameter=("diameter_cm", "count"),
        med_vedmasse=("vedmasse_m3ha", "count"),
    ).round(1).to_string())
    print()
    print(pd.crosstab(bev["art_hoved"], bev["kommune"]).to_string())
    v = bev["vedmasse_m3ha"].dropna()
    if len(v):
        print()
        print("Vedmasse m³/ha (Aarhus), percentiler 5/25/50/75/95:",
              np.percentile(v, [5, 25, 50, 75, 95]).round(0))
    print()
    print(f"Gemt: {paths.BEVOKSNINGER}")
    print(f"Gemt: {paths.BEVOKSNING_ARTER}")


if __name__ == "__main__":
    main()
