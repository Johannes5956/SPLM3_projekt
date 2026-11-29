"""Trin 4: fordeling af områder på train / val / test.

Læser:
    02data/interim/bevoksninger_vedmasse.gpkg   fra s02
    01configs/splits.yaml                       hvis den er låst (laast: true)

Skriver:
    01configs/splits.yaml                       forslag (kun hvis den ikke er låst)
    02data/interim/splits.csv                   split pr. bevoksning
    02data/interim/split_omraader.gpkg          områderne med split, til at se på kort
    03outputs/results/s04_splits.csv            oversigt pr. split og kommune

Regler:
  * Et område er altid helt i ét split, så nabobevoksninger ikke ender i både
    train og test (spatial leakage).
  * Holstebro: hvert område er en polygonfil (fx "Ryde plantage").
  * Aarhus: afdelinger, der ligger tættere end AARHUS_BUFFER_M, samles til ét
    område, fx "aarhus_afd127" (navngivet efter laveste afdelingsnummer).
  * Hver kommune deles for sig i ca. ANDEL (train/val/test), så begge kommuner
    er med i alle tre split, og der er mindst ét testområde i hver.
  * Forslaget vælges blandt FORSOEG tilfældige fordelinger (fast seed), så andelene
    rammes bedst muligt, og andelen af nåletræ ligner kommunens samlede.

Arbejdsgang:
  1. Kør s04. Den skriver et forslag i 01configs/splits.yaml.
  2. Se forslaget (og split_omraader.gpkg i QGIS). Flyt evt. områder mellem listerne.
  3. Sæt "laast: true" øverst. Derefter ændrer s04 aldrig filen, men kontrollerer
     den og laver splits.csv ud fra den.

Kør med ▷ i VS Code, eller fra projektmappen:  python -m src.pipeline.s04_splits
"""

import sys
from pathlib import Path

# Gør det muligt også at køre filen direkte (▷ i VS Code), ikke kun med python -m
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml

from src import paths

ANDEL = {"train": 0.70, "val": 0.15, "test": 0.15}
AARHUS_BUFFER_M = 100
FORSOEG = 5000
SEED = 0
NAAL = ["art_gran", "art_ædelgran", "art_fyr", "art_lærk", "art_andet_nål"]
SPLITS = ["train", "val", "test"]


# ------------------------------------------------------------------ områder
def aarhus_omraader(bev):
    """Saml Aarhus' afdelinger til områder efter afstand. Returnér navn pr. bevoksning."""
    a = bev[bev["kommune"] == "aarhus"].copy()
    a["afd"] = a["bevoksning_id"].str.extract(r"aarhus\|(\d+)")[0].astype(int)
    afd = a.dissolve(by="afd")[["geometry"]].reset_index()
    klynger = gpd.GeoDataFrame(geometry=list(afd.buffer(AARHUS_BUFFER_M).union_all().geoms), crs=bev.crs)
    afd = gpd.sjoin(afd, klynger, predicate="intersects").drop_duplicates("afd")
    navn = afd.groupby("index_right")["afd"].min().map(lambda n: f"aarhus_afd{n}")
    afd["omraade_split"] = afd["index_right"].map(navn)
    return a["afd"].map(afd.set_index("afd")["omraade_split"])


def omraade_tabel(bev):
    """Én række pr. område med antal bevoksninger med vedmasse og nåletræsandel."""
    d = bev.assign(med_v=bev["vedmasse_m3ha"].notna(), naal=bev[NAAL].sum(axis=1))
    return d.groupby(["kommune", "omraade_split"]).agg(
        n=("bevoksning_id", "size"),
        n_v=("med_v", "sum"),
        naal=("naal", "mean"),
        areal_ha=("areal_ha", "sum"),
    ).reset_index()


# ------------------------------------------------------------------ forslag
def foreslaa(omr, rng):
    """Fordel én kommunes områder. Vægtes efter antal bevoksninger med vedmasse."""
    w = omr["n_v"].to_numpy(float)
    w = np.where(w > 0, w, omr["n"].to_numpy(float))       # områder uden V tæller med antal
    naal, total, naal_alle = omr["naal"].to_numpy(), w.sum(), np.average(omr["naal"], weights=w)
    best, best_score = None, np.inf
    for _ in range(FORSOEG):
        order = rng.permutation(len(omr))
        split = np.full(len(omr), "train", dtype=object)
        filled = {"test": 0.0, "val": 0.0}
        for i in order:
            for s in ("test", "val"):
                if filled[s] < ANDEL[s] * total:
                    split[i] = s
                    filled[s] += w[i]
                    break
        if not all((split == s).any() for s in SPLITS):
            continue
        score = 0.0
        for s in SPLITS:
            m = split == s
            score += abs(w[m].sum() / total - ANDEL[s])
            score += 0.5 * abs(np.average(naal[m], weights=w[m]) - naal_alle)
        if score < best_score:
            best, best_score = split, score
    return best


def skriv_yaml(omr):
    linjer = [
        "# Fordeling af områder på train/val/test. Lavet af s04_splits.py.",
        "# Et område er altid helt i ét split. Flyt en linje for at flytte et område.",
        "# Sæt laast: true, når du er tilfreds. Så ændrer s04 aldrig filen igen.",
        "# Kommentaren viser kommune, antal bevoksninger (med vedmasse) og andel nåletræ.",
        "",
        "laast: false",
    ]
    for s in SPLITS:
        linjer += ["", f"{s}:"]
        d = omr[omr["split"] == s].sort_values(["kommune", "n_v"], ascending=[True, False])
        for r in d.itertuples():
            linjer.append(f"  - {r.omraade_split:32s} # {r.kommune:9s} {r.n:4d} ({r.n_v:4d})  nål {r.naal:4.0%}")
    paths.SPLITS.write_text("\n".join(linjer) + "\n", encoding="utf-8")


def laes_yaml():
    cfg = yaml.safe_load(paths.SPLITS.read_text(encoding="utf-8")) or {}
    if not cfg.get("laast"):
        return None
    tildeling = {}
    for s in SPLITS:
        for o in cfg.get(s) or []:
            if o in tildeling:
                raise ValueError(f"{o} står i både {tildeling[o]} og {s} i splits.yaml")
            tildeling[o] = s
    return tildeling


# ------------------------------------------------------------------ main
def main():
    bev = gpd.read_file(paths.BEVOKSNINGER_V, layer="bevoksninger")
    bev["omraade_split"] = bev["omraade"]
    is_a = bev["kommune"] == "aarhus"
    bev.loc[is_a, "omraade_split"] = aarhus_omraader(bev)
    omr = omraade_tabel(bev)

    tildeling = laes_yaml() if paths.SPLITS.exists() else None
    if tildeling is None:
        rng = np.random.default_rng(SEED)
        omr["split"] = None
        for k, idx in omr.groupby("kommune").groups.items():
            omr.loc[idx, "split"] = foreslaa(omr.loc[idx], rng)
        skriv_yaml(omr)
        print(f"Nyt forslag skrevet til {paths.SPLITS}. Se det igennem og sæt laast: true.")
    else:
        mangler = sorted(set(omr["omraade_split"]) - tildeling.keys())
        ukendte = sorted(tildeling.keys() - set(omr["omraade_split"]))
        if mangler:
            raise ValueError(f"Områder, der ikke står i splits.yaml: {mangler}")
        if ukendte:
            print(f"Advarsel: står i splits.yaml, men findes ikke i data: {ukendte}")
        omr["split"] = omr["omraade_split"].map(tildeling)
        print(f"Bruger låst fordeling fra {paths.SPLITS}.")

    bev["split"] = bev["omraade_split"].map(omr.set_index("omraade_split")["split"])

    # gem
    bev[["bevoksning_id", "kommune", "omraade", "omraade_split", "split"]].to_csv(
        paths.SPLIT_TABEL, index=False, encoding="utf-8")
    kort = bev.dissolve(by="omraade_split", aggfunc={"kommune": "first", "split": "first",
                                                     "bevoksning_id": "count"})
    kort = kort.rename(columns={"bevoksning_id": "bevoksninger"}).reset_index()
    kort.to_file(paths.SPLIT_OMRAADER, layer="omraader", driver="GPKG", mode="w")

    d = bev.assign(med_v=bev["vedmasse_m3ha"].notna(), naal=bev[NAAL].sum(axis=1))
    oversigt = d.groupby(["split", "kommune"]).agg(
        omraader=("omraade_split", "nunique"),
        bevoksninger=("bevoksning_id", "size"),
        med_vedmasse=("med_v", "sum"),
        andel_naal=("naal", "mean"),
        vedmasse_median=("vedmasse_m3ha", "median"),
    ).reindex(SPLITS, level=0)
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    oversigt.to_csv(paths.RESULTS / "s04_splits.csv")

    print()
    print(oversigt.round(2).to_string())
    print()
    tot = d.groupby("split")["med_v"].sum().reindex(SPLITS)
    print("Andel af bevoksninger med vedmasse:", (tot / tot.sum()).round(2).to_dict())
    print()
    print(f"Gemt: {paths.SPLIT_TABEL}")
    print(f"Gemt: {paths.SPLIT_OMRAADER}")
    print(f"Gemt: {paths.RESULTS / 's04_splits.csv'}")


if __name__ == "__main__":
    main()
