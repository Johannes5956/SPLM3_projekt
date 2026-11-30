"""Engangs-flytning: punktskyer og bånd fra den gamle struktur til 02data/dataset/.

Før:  02data/interim/punktskyer/<id>.npz (+ index.csv)
      02data/interim/baand/<id>.npz (+ valgt_vindue.json)
Efter: 02data/dataset/punktskyer/<kommune>/<plantage>/<litra>.npz
       02data/dataset/punktskyer/<kommune>/<plantage>/<litra>_baand.npz
       02data/dataset/punktskyer/valgt_vindue.json
       02data/interim/punktskyer_status.csv

Filerne flyttes (ikke kopieres), så det går hurtigt og ikke fylder dobbelt.
Kør s01 og s02 FØR dette script, så plantage og litra findes i bevoksningstabellen.
Scriptet kan køres flere gange; det, der allerede er flyttet, springes over.

Kør med ▷ i VS Code, eller fra projektmappen:  python -m src.pipeline.m01_flyt_til_dataset
"""

import sys
from pathlib import Path

# Gør det muligt også at køre filen direkte (▷ i VS Code), ikke kun med python -m
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import geopandas as gpd
import pandas as pd

from src import paths, stier

GAMMEL_PUNKT = paths.INTERIM / "punktskyer"
GAMMEL_BAAND = paths.INTERIM / "baand"


def flyt(fra, til):
    if not fra.exists():
        return False
    if til.exists():
        raise FileExistsError(f"{til} findes allerede; slet en af dem først")
    til.parent.mkdir(parents=True, exist_ok=True)
    fra.replace(til)
    return True


def main():
    gammel_index = GAMMEL_PUNKT / "index.csv"
    if not gammel_index.exists():
        print(f"Intet at flytte: {gammel_index} findes ikke.")
        return

    bev = gpd.read_file(paths.BEVOKSNINGER_V, layer="bevoksninger")
    if "litra" not in bev.columns:
        raise ValueError("Kør s01 og s02 først, så bevoksningstabellen har plantage og litra.")
    index = pd.read_csv(gammel_index)
    d = index.merge(bev[["bevoksning_id", "kommune", "plantage", "litra"]],
                    on=["bevoksning_id", "kommune"], how="left")
    ukendt = d["litra"].isna() & d["fil"].notna()
    if ukendt.any():
        print(f"Advarsel: {int(ukendt.sum())} punktskyer hører til litra, der ikke længere er med "
              f"(fx udelukket), og bliver liggende: {d.loc[ukendt, 'bevoksning_id'].head(3).tolist()}")
    d = d[~ukendt]

    n_p = n_b = 0
    for r in d[d["fil"].notna()].itertuples():
        n_p += flyt(GAMMEL_PUNKT / r.fil, stier.punktsky(r))
        n_b += flyt(GAMMEL_BAAND / r.fil, stier.baand_pr_punkt(r))
    vindue = flyt(GAMMEL_BAAND / "valgt_vindue.json", paths.VALGT_VINDUE)

    d.drop(columns=["fil", "plantage", "litra"]).to_csv(paths.PUNKTSKY_STATUS, index=False)
    gammel_index.unlink()
    for mappe in (GAMMEL_PUNKT, GAMMEL_BAAND):
        if mappe.exists() and not any(mappe.iterdir()):
            mappe.rmdir()

    print(f"Flyttet: {n_p} punktskyer, {n_b} bånd-filer" + (", valgt_vindue.json" if vindue else ""))
    print(f"Gemt: {paths.PUNKTSKY_STATUS}")
    tilbage = [m for m in (GAMMEL_PUNKT, GAMMEL_BAAND) if m.exists()]
    if tilbage:
        print(f"Bemærk: der ligger stadig filer i {', '.join(map(str, tilbage))}")


if __name__ == "__main__":
    main()
