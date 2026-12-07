"""Kontrol 3: forudsagt mod sand vedmasse for en modelkørsel.

Ændrer ingen data; laver kun en figur.

Læser:
    <kørsel>/forudsigelser.csv     fra train_pointnext.py eller evaluer_pointnext.py

Skriver:
    <kørsel>/forudsigelser.png                        val og test, med 1:1-linje
    03outputs/figures/k03_<model>_<kørsel>.png        samme figur, til rapporten

Kørsel: uden argument bruges den nyeste færdige PointNeXt-kørsel (ikke _hurtig).
Positiv bias = modellen forudsiger for meget.

Kør med ▷ i VS Code, eller fra projektmappen:
    python -m src.kontrol.k03_forudsigelser
    python -m src.kontrol.k03_forudsigelser 03outputs/results/pointnext_s/20261203_2343
"""
import sys
from pathlib import Path

# Gør det muligt også at køre filen direkte (▷ i VS Code), ikke kun med python -m
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import paths

MODEL = "pointnext_s"       # mappen under 03outputs/results, der søges i uden argument
SPLITS = ["val", "test"]
FARVER = [("aarhus", "#1f77b4"), ("holstebro", "#d62728")]   # samme som k01


def nyeste_koersel():
    kandidater = [m for m in (paths.RESULTS / MODEL).glob("*")
                  if (m / "forudsigelser.csv").exists() and not m.name.endswith("_hurtig")]
    if not kandidater:
        raise SystemExit(f"Ingen færdige kørsler med forudsigelser.csv i {paths.RESULTS / MODEL}")
    return max(kandidater, key=lambda m: m.name)


def tal(g):
    fejl = g["forudsagt"] - g["sand"]
    return {"n": len(g),
            "r2": 1 - (fejl ** 2).sum() / ((g["sand"] - g["sand"].mean()) ** 2).sum(),
            "rmse": float(np.sqrt((fejl ** 2).mean())),
            "bias": float(fejl.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("koersel", nargs="?", help="mappe med forudsigelser.csv (standard: nyeste kørsel)")
    args = ap.parse_args()
    mappe = Path(args.koersel) if args.koersel else nyeste_koersel()
    d = pd.read_csv(mappe / "forudsigelser.csv")

    lim = [0, max(d["sand"].max(), d["forudsagt"].max()) * 1.05]
    fig, axes = plt.subplots(1, len(SPLITS), figsize=(5 * len(SPLITS), 5), sharey=True)
    print(f"Kørsel: {mappe}")
    for ax, split in zip(axes, SPLITS):
        g = d[d["split"] == split]
        for k, farve in FARVER:
            gk = g[g["kommune"] == k]
            ax.scatter(gk["sand"], gk["forudsagt"], s=8, alpha=0.5, color=farve, label=f"{k} (n={len(gk)})")
        ax.plot(lim, lim, "k--", lw=1, label="1:1")
        s = tal(g)
        ax.set_title(f"{split}: R²={s['r2']:.2f}, RMSE={s['rmse']:.0f} m³/ha, bias={s['bias']:+.0f} m³/ha",
                     fontsize=10)
        ax.set_xlabel("Sand vedmasse (m³/ha)")
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        ax.legend(loc="upper left", fontsize=8)
        print(f"  {split:5s} n={s['n']:4d}  R²={s['r2']:.3f}  RMSE={s['rmse']:.1f}  bias={s['bias']:+.1f}")
    axes[0].set_ylabel("Forudsagt vedmasse (m³/ha)")
    fig.suptitle(f"{MODEL} · {mappe.name}", fontsize=10, y=1.0)
    fig.tight_layout()

    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    rapport = paths.FIGURES / f"k03_{MODEL}_{mappe.name}.png"
    for fil in (mappe / "forudsigelser.png", rapport):
        fig.savefig(fil, dpi=150, bbox_inches="tight", pad_inches=0.1)
    print(f"Figur: {mappe / 'forudsigelser.png'}\n       {rapport}")


if __name__ == "__main__":
    main()
