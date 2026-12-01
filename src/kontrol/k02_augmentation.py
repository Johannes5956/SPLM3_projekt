"""Kontrol 2: figur med de 8 augmenteringsvarianter for én litra (til rapporten).

Læser:
    02data/dataset/labels.gpkg, augment_plan.csv, punktskyer/ og orto/

Skriver:
    03outputs/figures/k02_augmentation_<litra>.png   (300 dpi)

Figuren har en kolonne pr. variant (0-7) og tre rækker:
    1. punktsky set oppefra (farve = højde over terræn)
    2. punktsky set fra syd (x mod højde) - viser at højden ikke ændres
    3. ortofoto af hele litraen i RGB med samme rotation, spejling og lys
       (modellen ser et udsnit på udsnit_px; udsnittets placering varierer pr. variant)
Over hver kolonne står varianten, fx "5: 90°, spejlet".
En lille nordpil i første række viser, hvor det oprindelige nord er endt.

Vælg litra med LITRA herunder (bevoksning_id fra labels.gpkg). Tom = en
automatisk valgt train-litra med både punktsky og ortofoto.

Kør med ▷ i VS Code, eller fra projektmappen:  python -m src.kontrol.k02_augmentation
"""

import sys
from pathlib import Path

# Gør det muligt også at køre filen direkte (▷ i VS Code), ikke kun med python -m
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import augment, paths, stier
from src.datasets import faelles
from src.datasets.orto_dataset import OrtoDataset

LITRA = ""                 # fx "aarhus|137e" eller "holstebro|Ryde plantage|3d"
N_PUNKTER = 4096           # som modellen ser det
DPI = 300


def vaelg_litra(rows):
    """Første train-litra på 0,3-1,5 ha med alle filer (et overskueligt eksempel)."""
    har = (rows["orto_B4_NIR"] != "") & (rows["punktsky"] != "")
    ok = rows[har & rows["areal_ha"].between(0.3, 1.5)]
    if ok.empty:
        ok = rows[har]
    if ok.empty:
        raise ValueError("Ingen train-litra har både punktsky og ortofoto")
    return ok.iloc[0]["bevoksning_id"]


def nordpil(ax, rot90, spejl):
    """Pil der viser det oprindelige nord efter spejling og rotation."""
    v = augment.punktsky(np.array([[0.0, 1.0, 0.0]]), rot90, spejl)[0, :2]
    ax.annotate("", xy=(0.88 + 0.08 * v[0], 0.85 + 0.08 * v[1]), xytext=(0.88, 0.85),
                xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.text(0.88 + 0.12 * v[0], 0.85 + 0.12 * v[1], "N", transform=ax.transAxes,
            ha="center", va="center", fontsize=7)


def main():
    plan = faelles.Plan()
    cfg = plan.cfg
    orto = OrtoDataset("train", kanaler=["R", "G", "B"])
    rows = orto.rows
    litra = LITRA or vaelg_litra(rows)
    row = rows[rows["bevoksning_id"] == litra]
    if row.empty or not row.iloc[0]["punktsky"]:
        raise ValueError(f"{litra} er ikke en train-litra med både punktsky og ortofoto")
    row = row.iloc[0]

    with np.load(paths.DATASET / row.punktsky) as d:
        xyz_alle = d["xyz"]
    img = orto.laes(row)
    zmax = float(np.percentile(xyz_alle[:, 2], 99.5))
    R = float(np.abs(xyz_alle[:, :2]).max()) * 1.05      # samme akser i alle paneler

    fig, axes = plt.subplots(3, 8, figsize=(20, 7.6), gridspec_kw={"height_ratios": [1, 0.5, 1]})
    for v in range(8):
        p = plan.row(litra, v)
        rng = np.random.default_rng(p.seed)
        idx = augment.sample_punkter(len(xyz_alle), N_PUNKTER, rng)
        xyz = augment.punktsky(xyz_alle[idx], p.rot90, p.spejl, cfg["punktsky"].get("jitter_m", 0), rng)

        ax = axes[0, v]
        o = np.argsort(xyz[:, 2])
        ax.scatter(xyz[o, 0], xyz[o, 1], c=xyz[o, 2], s=0.6, cmap="viridis", vmin=0, vmax=zmax)
        ax.set_xlim(-R, R); ax.set_ylim(-R, R)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{v}: {p.beskrivelse}", fontsize=10)
        nordpil(ax, p.rot90, p.spejl)

        ax = axes[1, v]
        ax.scatter(xyz[:, 0], xyz[:, 2], c=xyz[:, 2], s=0.4, cmap="viridis", vmin=0, vmax=zmax)
        ax.set_xlim(-R, R); ax.set_ylim(0, zmax * 1.05); ax.set_xticks([])
        if v:
            ax.set_yticklabels([])

        u = augment.billede(img, p.rot90, p.spejl, [p.lys_B1, p.lys_B2, p.lys_B3, p.lys_B4])
        rgb = np.moveaxis(u[:3], 0, -1).astype(np.float32) / 255
        rgb = np.clip(rgb / max(np.percentile(rgb[u[3] > 0], 99), 1e-3), 0, 1)   # kun visning
        rgb[u[3] == 0] = 1.0                                                     # nodata = hvid
        ax = axes[2, v]
        ax.imshow(rgb); ax.set_xticks([]); ax.set_yticks([])

    axes[0, 0].set_ylabel("Punktsky oppefra", fontsize=10)
    axes[1, 0].set_ylabel("Fra siden\nhøjde (m)", fontsize=10)
    axes[2, 0].set_ylabel("Ortofoto RGB", fontsize=10)
    fig.suptitle(f"De 8 augmenteringsvarianter for {row.kommune} {row.plantage} {row.litra} "
                 f"({row.art_hoved}, {row.areal_ha:.2f} ha)", fontsize=13)
    fig.tight_layout()

    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    navn = stier._del(f"{row.kommune}_{row.plantage}_{row.litra}").replace(" ", "_")
    ud = paths.FIGURES / f"k02_augmentation_{navn}.png"
    fig.savefig(ud, dpi=DPI)
    print(f"Gemt: {ud}")


if __name__ == "__main__":
    main()
