"""Trin 8: fast augmenteringsplan - 8 varianter pr. train-litra.

Læser:
    02data/dataset/labels.gpkg     train-litra og stier (s07)
    02data/dataset/orto/...B4_NIR  for at vælge udsnit inden for polygonen
    01configs/augmentation.yaml    indstillinger og laast

Skriver (kun hvis augmentation.yaml ikke er låst):
    02data/dataset/augment_plan.csv   én række pr. train-litra og variant (0-7)

Kolonner:
    bevoksning_id, variant
    rot90, spejl                 fælles for begge modeller (variant 0 = original)
    seed                         til udvælgelse af punkter og jitter i punktskyen
    lys_B1 .. lys_B4             lysfaktor pr. ortofoto-bånd (variant 0 = 1,0)
    udsnit_cx, udsnit_cy         udsnittets centrum i pixel i litraens ortofoto
    beskrivelse                  fx "90°, spejlet"

Udsnittets centrum er en tilfældig pixel inden for polygonen, så udsnittet
altid har skov i midten. Alt trækkes med et fast seed, så planen er den samme,
hvis den laves igen. Er augmentation.yaml låst, ændres planen aldrig, men den
kontrolleres mod labels.gpkg.

Kør med ▷ i VS Code, eller fra projektmappen:  python -m src.pipeline.s08_augment_plan
"""

import sys
from pathlib import Path

# Gør det muligt også at køre filen direkte (▷ i VS Code), ikke kun med python -m
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from src import augment, paths


def tilfaeldig_pixel(tif, rng):
    """(cx, cy) for en tilfældig pixel med data (ikke nodata) i et bånd."""
    with rasterio.open(tif) as src:
        a = src.read(1)
    ys, xs = np.nonzero(a)
    if len(xs) == 0:
        return a.shape[1] // 2, a.shape[0] // 2
    i = rng.integers(len(xs))
    return int(xs[i]), int(ys[i])


def lav_plan(train, cfg):
    rng = np.random.default_rng(cfg.get("seed", 0))
    lys = cfg["orto"].get("lys_pct", 0) / 100
    rows = []
    for r in train.itertuples():
        for v, (rot90, spejl) in enumerate(augment.VARIANTER):
            fak = np.ones(4) if v == 0 or lys == 0 else rng.uniform(1 - lys, 1 + lys, 4)
            cx, cy = tilfaeldig_pixel(paths.DATASET / r.orto_B4_NIR, rng) if r.orto_B4_NIR else (-1, -1)
            rows.append({
                "bevoksning_id": r.bevoksning_id, "variant": v,
                "rot90": rot90, "spejl": spejl,
                "seed": int(rng.integers(2**31 - 1)),
                **{f"lys_B{b + 1}": round(float(fak[b]), 4) for b in range(4)},
                "udsnit_cx": cx, "udsnit_cy": cy,
                "beskrivelse": augment.tekst(rot90, spejl),
            })
    return pd.DataFrame(rows)


def main():
    cfg = augment.load_cfg()
    lab = gpd.read_file(paths.LABELS, layer="labels")
    train = lab[lab["split"] == "train"].reset_index(drop=True)

    if cfg.get("laast") and paths.AUGMENT_PLAN.exists():
        plan = pd.read_csv(paths.AUGMENT_PLAN)
        mangler = sorted(set(train["bevoksning_id"]) - set(plan["bevoksning_id"]))
        ekstra = sorted(set(plan["bevoksning_id"]) - set(train["bevoksning_id"]))
        if mangler:
            raise ValueError(f"{len(mangler)} train-litra mangler i den låste plan, fx {mangler[:3]}. "
                             "Sæt laast: false og kør igen for at lave en ny plan.")
        if ekstra:
            print(f"Advarsel: {len(ekstra)} litra i planen er ikke længere i train (ignoreres)")
        print(f"Bruger låst plan fra {paths.AUGMENT_PLAN}.")
    else:
        if cfg.get("laast"):
            print("augmentation.yaml er låst, men der er ingen plan endnu; laver den.")
        print(f"Laver plan for {len(train)} train-litra x 8 varianter ...")
        plan = lav_plan(train, cfg)
        plan.to_csv(paths.AUGMENT_PLAN, index=False, encoding="utf-8")

    print()
    print(plan.groupby(["variant", "beskrivelse"]).size().rename("litra").to_string())
    lys = plan[[f"lys_B{b}" for b in range(1, 5)]].to_numpy()
    print(f"\nLysfaktorer: {lys.min():.3f} - {lys.max():.3f}")
    print(f"Gemt: {paths.AUGMENT_PLAN}")


if __name__ == "__main__":
    main()
