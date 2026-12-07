"""Trin 9: højdetjek - LiDAR-højder og afvigelse fra tabellens højde, skrevet ind i labels.gpkg.

Læser:
    02data/dataset/labels.gpkg         fra s07
    02data/dataset/punktskyer/...      fra s03

Skriver:
    02data/dataset/labels.gpkg         samme fil og lag, med kolonnerne (for mål = p90, p95, tophoejde):
        hoejde_lidar_<mål>_m    LiDAR-højden for litraen (se src/hoejde.py)
        hoejde_afvig_<mål>_m    hoejde_lidar_<mål>_m - hoejde_m (positiv = LiDAR højere end tabellen)

Ingen rækker fjernes. Modellerne kan udelade litra med for stor afvigelse via
hoejde_maal og maks_hoejde_afvig_m i deres config. Litra uden tabelhøjde eller med
for få punkter får tom afvigelse og udelades aldrig.

s07 laver labels.gpkg forfra, så kør s09 igen, hver gang s07 er kørt.

Kør med ▷ i VS Code, eller fra projektmappen:  python -m src.pipeline.s09_hoejdetjek
"""
import sys
from pathlib import Path

# Gør det muligt også at køre filen direkte (▷ i VS Code), ikke kun med python -m
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import geopandas as gpd
import numpy as np
import pandas as pd

from src import paths
from src.hoejde import lidar_hoejder

MAAL = ["p90", "p95", "tophoejde"]      # mål, der gemmes i labels.gpkg
GRAENSER = [8, 10, 13, 15]              # kun til oversigten


def hoejder(sti):
    with np.load(paths.DATASET / sti) as d:
        return lidar_hoejder(d["xyz"])


def main():
    lab = gpd.read_file(paths.LABELS, layer="labels")
    # gamle kolonner fra første udgave af s09
    lab = lab.drop(columns=[c for c in ("hoejde_lidar_m", "hoejde_afvig_m") if c in lab.columns])
    har = lab["punktsky"].fillna("") != ""
    print(f"Beregner LiDAR-højder for {int(har.sum())} litra ...")
    h = pd.DataFrame([hoejder(s) for s in lab.loc[har, "punktsky"]], index=lab.index[har])
    for m in MAAL:
        lab[f"hoejde_lidar_{m}_m"] = h[m].reindex(lab.index).round(2)
        lab[f"hoejde_afvig_{m}_m"] = (lab[f"hoejde_lidar_{m}_m"] - lab["hoejde_m"]).round(2)
    lab.to_file(paths.LABELS, layer="labels", driver="GPKG", mode="w")

    # oversigt: hvor mange litra med vedmasse hver grænse udelader, pr. mål
    d = lab[lab["vedmasse_m3ha"].notna()]
    print(f"\nLitra med vedmasse: {len(d)}. Udelades med |afvigelse| >= grænse:")
    rows = []
    for m in MAAL:
        afv = d[f"hoejde_afvig_{m}_m"].abs()
        for g in GRAENSER:
            ud = d[afv >= g]
            rows.append({"mål": m, "grænse_m": g, "i_alt": len(ud),
                         **{f"{k}_{s}": int(((ud["kommune"] == k) & (ud["split"] == s)).sum())
                            for k in ("aarhus", "holstebro") for s in ("train", "val", "test")}})
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nGemt: {paths.LABELS} (kolonnerne hoejde_lidar_<mål>_m og hoejde_afvig_<mål>_m)")


if __name__ == "__main__":
    main()
