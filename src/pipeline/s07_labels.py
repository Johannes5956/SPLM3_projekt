"""Trin 7: labels.gpkg - én række pr. litra med alt, hvad modellerne skal bruge.

Læser:
    02data/interim/bevoksninger_vedmasse.gpkg   labels og polygoner (s01 + s02)
    02data/interim/splits.csv                   split (s04)
    02data/interim/punktskyer_status.csv        punkter pr. litra (s03)
    02data/dataset/punktskyer/ og orto/         findes filerne? (s03, s05, s06)

Skriver:
    02data/dataset/labels.gpkg   lag "labels", én række pr. litra, med geometri

Kolonner:
    id         bevoksning_id, kommune, plantage, litra
    geografi   geometry, centrum_x, centrum_y, areal_ha
    labels     vedmasse_m3ha, hoejde_m, diameter_cm, aargang, alder, stamtal_ha,
               grundflade_m2ha, art_hoved, art_<gruppe> (andele), v_kilde, v_fejl
    split      split (train/val/test), split_omraade
    LiDAR      n_punkter, n_total, punkter_pr_m2
    filer      punktsky, baand_pr_punkt, orto_B1_R, orto_B2_G, orto_B3_B, orto_B4_NIR
               (sti relativt til 02data/dataset; tom hvis filen ikke findes)

En model åbner labels.gpkg, vælger fx split == "train" og læser de filer, den
skal bruge, via stierne i rækken.

Kør med ▷ i VS Code, eller fra projektmappen:  python -m src.pipeline.s07_labels
"""

import sys
from pathlib import Path

# Gør det muligt også at køre filen direkte (▷ i VS Code), ikke kun med python -m
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import geopandas as gpd
import pandas as pd

from src import paths, stier
from src.arter import ARTSGRUPPER

LIDAR_AAR = 2025        # LiDAR og ortofoto er optaget i foråret 2025


def sti_hvis_findes(p):
    return stier.relativ(p) if p.exists() else ""


def main():
    bev = gpd.read_file(paths.BEVOKSNINGER_V, layer="bevoksninger")
    splits = pd.read_csv(paths.SPLIT_TABEL)[["bevoksning_id", "split", "omraade_split"]]
    status = pd.read_csv(paths.PUNKTSKY_STATUS)[["bevoksning_id", "n_punkter", "n_total", "punkter_pr_m2"]]

    d = (bev.merge(splits.rename(columns={"omraade_split": "split_omraade"}), on="bevoksning_id", how="left")
            .merge(status, on="bevoksning_id", how="left"))
    if d["split"].isna().any():
        print(f"Advarsel: {int(d['split'].isna().sum())} litra har ingen split. Kør s04 igen.")

    c = d.geometry.centroid
    d["centrum_x"], d["centrum_y"] = c.x.round(2), c.y.round(2)
    d["alder"] = LIDAR_AAR - d["aargang"].round()
    for col in ["stamtal_ha", "grundflade_m2ha", "v_fejl"]:
        if col not in d.columns:
            d[col] = None

    d["punktsky"] = d.apply(lambda r: sti_hvis_findes(stier.punktsky(r)), axis=1)
    d["baand_pr_punkt"] = d.apply(lambda r: sti_hvis_findes(stier.baand_pr_punkt(r)), axis=1)
    for b, navn in stier.BAAND_FILER.items():
        d[f"orto_{navn}"] = d.apply(lambda r, b=b: sti_hvis_findes(stier.orto(r, b)), axis=1)

    cols = (["bevoksning_id", "kommune", "plantage", "litra",
             "centrum_x", "centrum_y", "areal_ha",
             "vedmasse_m3ha", "hoejde_m", "diameter_cm", "aargang", "alder",
             "stamtal_ha", "grundflade_m2ha", "art_hoved"]
            + [f"art_{g}" for g in ARTSGRUPPER]
            + ["v_kilde", "v_fejl", "split", "split_omraade",
               "n_punkter", "n_total", "punkter_pr_m2",
               "punktsky", "baand_pr_punkt"] + [f"orto_{n}" for n in stier.BAAND_FILER.values()]
            + ["geometry"])
    d = gpd.GeoDataFrame(d[cols], geometry="geometry", crs=bev.crs)
    paths.DATASET.mkdir(parents=True, exist_ok=True)
    d.to_file(paths.LABELS, layer="labels", driver="GPKG", mode="w")

    # rapport
    fil_cols = ["punktsky", "baand_pr_punkt"] + [f"orto_{n}" for n in stier.BAAND_FILER.values()]
    print(f"Litra: {len(d)}")
    print()
    print("Antal pr. kommune og split (med vedmasse i parentes):")
    t = d.groupby(["kommune", "split"]).agg(litra=("bevoksning_id", "size"),
                                            med_vedmasse=("vedmasse_m3ha", "count"))
    print(t.unstack("split").to_string())
    print()
    print("Litra med fil:")
    print(d.groupby("kommune")[fil_cols].agg(lambda s: (s != "").sum()).T.to_string())
    print()
    print(f"Gemt: {paths.LABELS}")


if __name__ == "__main__":
    main()
