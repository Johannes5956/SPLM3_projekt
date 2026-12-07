"""Kontrol 4: træningsforløbet for en modelkørsel (loss og val pr. epoke).

Ændrer ingen data; laver kun en figur.

Læser:
    <kørsel>/log.csv     fra train_pointnext.py (én række pr. epoke)

Skriver:
    <kørsel>/traening.png                           train-loss og val-RMSE pr. epoke
    03outputs/figures/k04_<model>_<kørsel>.png      samme figur, til rapporten

Train-loss er Huber-loss (smoothl1) på standardiseret vedmasse; val-RMSE er i m³/ha.
Val køres kun hver val_hver. epoke, så den kurve har færre punkter.
Kørsel: uden argument bruges den nyeste kørsel med log.csv (ikke _hurtig).

Kør med ▷ i VS Code, eller fra projektmappen:
    python -m src.kontrol.k04_traening
    python -m src.kontrol.k04_traening 03outputs/results/pointnext_s/20261203_2343
"""
import sys
from pathlib import Path

# Gør det muligt også at køre filen direkte (▷ i VS Code), ikke kun med python -m
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import paths

MODEL = "pointnext_s"       # mappen under 03outputs/results, der søges i uden argument
FARVE = "#1f77b4"


def nyeste_koersel():
    kandidater = [m for m in (paths.RESULTS / MODEL).glob("*")
                  if (m / "log.csv").exists() and not m.name.endswith("_hurtig")]
    if not kandidater:
        raise SystemExit(f"Ingen kørsler med log.csv i {paths.RESULTS / MODEL}")
    return max(kandidater, key=lambda m: m.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("koersel", nargs="?", help="mappe med log.csv (standard: nyeste kørsel)")
    args = ap.parse_args()
    mappe = Path(args.koersel) if args.koersel else nyeste_koersel()
    log = pd.read_csv(mappe / "log.csv")
    val = log[log["val_rmse"].notna()]
    bedst = val.loc[val["val_rmse"].idxmin()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(log["epoke"], log["train_loss"], color=FARVE, lw=1.5)
    for e, xy, ha in ((log["epoke"].iloc[0], (8, -2), "left"), (log["epoke"].iloc[-1], (0, 12), "right")):
        r = log[log["epoke"] == e].iloc[0]
        ax1.scatter([e], [r["train_loss"]], s=18, color=FARVE, zorder=3)
        ax1.annotate(f"epoke {e}: {r['train_loss']:.3f}", (e, r["train_loss"]),
                     textcoords="offset points", xytext=xy, ha=ha, fontsize=8)
    ax1.set_title("Train-loss (Huber på standardiseret vedmasse)", fontsize=10)
    ax1.set_xlabel("Epoke")
    ax1.set_ylabel("Huber-loss")
    ax1.set_ylim(0, log["train_loss"].max() * 1.1)

    ax2.plot(val["epoke"], val["val_rmse"], color=FARVE, lw=1.5, marker="o", ms=4)
    ax2.scatter([bedst["epoke"]], [bedst["val_rmse"]], s=60, facecolors="none", edgecolors="k", zorder=3)
    ax2.annotate(f"bedste: epoke {int(bedst['epoke'])}, {bedst['val_rmse']:.0f} m³/ha",
                 (bedst["epoke"], bedst["val_rmse"]), textcoords="offset points",
                 xytext=(-10, -16), ha="right", fontsize=8)
    ax2.set_title("Val-RMSE (bedste model gemmes)", fontsize=10)
    ax2.set_xlabel("Epoke")
    ax2.set_ylabel("RMSE (m³/ha)")
    ax2.set_ylim(bottom=0)

    for ax in (ax1, ax2):
        ax.grid(axis="y", color="0.9")
        ax.set_xlim(0, log["epoke"].max() + 1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"{MODEL} · {mappe.name}", fontsize=10)
    fig.tight_layout()

    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    rapport = paths.FIGURES / f"k04_{MODEL}_{mappe.name}.png"
    for fil in (mappe / "traening.png", rapport):
        fig.savefig(fil, dpi=150, bbox_inches="tight", pad_inches=0.1)
    print(f"Kørsel: {mappe}")
    print(f"  train-loss: {log['train_loss'].iloc[0]:.3f} -> {log['train_loss'].iloc[-1]:.3f}")
    print(f"  bedste val-RMSE: {bedst['val_rmse']:.1f} m³/ha i epoke {int(bedst['epoke'])}")
    print(f"Figur: {mappe / 'traening.png'}\n       {rapport}")


if __name__ == "__main__":
    main()
