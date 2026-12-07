"""Kontrol 1: passer LiDAR-højden med tabellens højde?

Ændrer ingen data; laver kun tal og en figur.

Læser:
    02data/dataset/labels.gpkg                    fra s07 (tabelhøjden: hoejde_m)
    02data/dataset/punktskyer/.../<litra>.npz     fra s03

Bruger de samme litra som modellen: litra med punktsky og vedmasse. Litra uden
tabelhøjde (eller med under 10 punkter over 2 m) kan ikke sammenlignes og er ikke med;
dem udelader modellen heller aldrig.

Skriver:
    03outputs/results/k01_hoejde.csv            r, bias og RMSE pr. LiDAR-mål, kommune og art
    03outputs/results/k01_hoejde_fordeling.csv  hvor mange der afviger <1, 1-3, 3-5, >5 m
    03outputs/results/k01_hoejde_afvigere.csv   bevoksninger, der afviger mere end AFVIG_M
    03outputs/figures/k01_hoejde.png            tabel mod LiDAR, med 1:1-linje

LiDAR-mål (src/hoejde.py, kun punkter over 2 m):
    p90, p95, p99   percentiler af alle litraens punkthøjder
    tophoejde       gennemsnit af højeste punkt i hver 10 x 10 m-celle

Positiv bias = LiDAR er højere end tabellen. Det forventes, fordi træerne er
vokset, siden tabellen blev registreret.

--maks-afvig X: scenarie for udeladelse med |LiDAR-højde - tabelhøjde| >= X m, én graf
pr. mål i SCENARIE (p90, p95, tophoejde). Hver graf viser sin egen LiDAR-højde; de
udeladte efter netop det mål er kryds (grøn p90, orange p95, lilla tophøjde), og r/RMSE
i titlen er for de beholdte. Skriver i stedet:
    03outputs/figures/k01_hoejde_scenarie_maksX.png
    03outputs/results/k01_hoejde_scenarie_maksX.csv     antal udeladt (pr. kommune og split) og r/RMSE pr. mål
    03outputs/results/k01_hoejde_udeladte_maksX.csv     hvilke bevoksninger hvert mål udelader
Det mål, modellen bruger, vælges med hoejde_maal i model-configen.

Kør med ▷ i VS Code, eller fra projektmappen:
    python -m src.kontrol.k01_hoejde
    python -m src.kontrol.k01_hoejde --maks-afvig 10
"""

import sys
from pathlib import Path

# Gør det muligt også at køre filen direkte (▷ i VS Code), ikke kun med python -m
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import paths
from src.hoejde import MAAL as HOEJDE_MAAL, lidar_hoejder as beregn_hoejder

AFVIG_M = 1.0               # grænse for afviger-listen (m)
MAAL = list(HOEJDE_MAAL)    # p90, p95, p99, tophoejde
SCENARIE = [("p90", "#2ca02c"), ("p95", "#ff7f0e"), ("tophoejde", "#9467bd")]  # grøn, orange, lilla
KOMMUNER = [("aarhus", "#1f77b4"), ("holstebro", "#d62728")]
KLASSER = [0, 1, 3, 5, np.inf]
KLASSE_NAVNE = ["under 1 m", "1-3 m", "3-5 m", "over 5 m"]


def lidar_hoejder(row):
    with np.load(paths.DATASET / row.punktsky) as d:
        return beregn_hoejder(d["xyz"])


def stats(d, maal):
    diff = d[maal] - d["hoejde_m"]
    return {"n": len(d), "r": d[[maal, "hoejde_m"]].corr().iloc[0, 1],
            "bias_m": diff.mean(), "rmse_m": np.sqrt((diff ** 2).mean()),
            "andel_under_1m": (diff.abs() < 1).mean()}


def scenarie(d, x):
    """Én graf pr. mål i SCENARIE: hvem udelades med |højde - tabelhøjde| >= x, og hvordan ser resten ud."""
    suf = f"_maks{x:g}"
    ud = {m: (d[m] - d["hoejde_m"]).abs() >= x for m, _ in SCENARIE}

    fig, axes = plt.subplots(1, len(SCENARIE), figsize=(5 * len(SCENARIE), 5), sharey=True)
    lim = [0, max(d["hoejde_m"].max(), d[[m for m, _ in SCENARIE]].max().max()) + 2]
    rows = []
    for ax, (m, farve) in zip(axes, SCENARIE):
        beh, udl = d[~ud[m]], d[ud[m]]
        for k, kf in KOMMUNER:
            g = beh[beh["kommune"] == k]
            ax.scatter(g["hoejde_m"], g[m], s=6, alpha=0.35, color=kf, label=k)
        ax.scatter(udl["hoejde_m"], udl[m], s=16, marker="x", lw=1.0, color=farve,
                   label=f"udeladt efter {m} (n={len(udl)})")
        ax.plot(lim, lim, "k--", lw=1, label="1:1")
        ax.plot(lim, [lim[0] + x, lim[1] + x], ":", color="0.4", lw=1, label=f"1:1 ± {x:g} m")
        ax.plot(lim, [lim[0] - x, lim[1] - x], ":", color="0.4", lw=1)
        s = stats(beh, m)
        ax.set_title(f"{m}: {len(udl)} udeladt · beholdte r={s['r']:.2f}, bias={s['bias_m']:+.1f} m, "
                     f"RMSE={s['rmse_m']:.1f} m", fontsize=9.5)
        ax.set_xlabel("Tabelhøjde (m)")
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        ax.legend(loc="lower right", fontsize=7.5)
        rows.append({"maal": m, "udeladt": len(udl),
                     **{f"udeladt_{k}": int((udl["kommune"] == k).sum()) for k, _ in KOMMUNER},
                     **{f"udeladt_{sp}": int((udl["split"] == sp).sum()) for sp in ("train", "val", "test")},
                     "beholdt": len(beh), "r": s["r"], "bias_m": s["bias_m"], "rmse_m": s["rmse_m"]})
    axes[0].set_ylabel("LiDAR-højde (m)")
    fig.tight_layout()
    fig.savefig(paths.FIGURES / f"k01_hoejde_scenarie{suf}.png", dpi=150, bbox_inches="tight", pad_inches=0.1)

    res = pd.DataFrame(rows)
    res.round(3).to_csv(paths.RESULTS / f"k01_hoejde_scenarie{suf}.csv", index=False)
    liste = d[["bevoksning_id", "kommune", "split", "art_hoved", "hoejde_m"] + [m for m, _ in SCENARIE]].copy()
    for m, _ in SCENARIE:
        liste[f"udeladt_{m}"] = ud[m]
    liste = liste[liste[[f"udeladt_{m}" for m, _ in SCENARIE]].any(axis=1)]
    liste.round(2).to_csv(paths.RESULTS / f"k01_hoejde_udeladte{suf}.csv", index=False)

    kombi = pd.Series([" + ".join(m for m, _ in SCENARIE if ud[m].iloc[i]) for i in range(len(d))])
    print(f"\nScenarie: udelad |LiDAR-højde - tabelhøjde| >= {x:g} m ({len(d)} litra)")
    print(res[["maal", "udeladt", "udeladt_aarhus", "udeladt_holstebro", "udeladt_train", "udeladt_val",
               "udeladt_test", "r", "bias_m", "rmse_m"]].round(2).to_string(index=False))
    print("\nUdeladt af hvilke mål (overlap):")
    print(kombi[kombi != ""].value_counts().to_string())
    print(f"\nGemt: {paths.FIGURES / f'k01_hoejde_scenarie{suf}.png'}")
    print(f"Gemt: {paths.RESULTS / f'k01_hoejde_scenarie{suf}.csv'}")
    print(f"Gemt: {paths.RESULTS / f'k01_hoejde_udeladte{suf}.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maks-afvig", type=float,
                    help="scenarie: udelad |LiDAR-højde - tabelhøjde| >= denne værdi (m), pr. mål")
    args = ap.parse_args()
    lab = gpd.read_file(paths.LABELS, layer="labels")
    d = lab[(lab["punktsky"].fillna("") != "") & lab["vedmasse_m3ha"].notna()]   # samme som modellen
    print(f"Litra med punktsky og vedmasse: {len(d)}, heraf uden tabelhøjde (ikke med her): "
          f"{int(d['hoejde_m'].isna().sum())}")
    d = (d[d["hoejde_m"].notna()]
         [["bevoksning_id", "kommune", "plantage", "litra", "split", "art_hoved", "hoejde_m",
           "aargang", "vedmasse_m3ha", "punktsky"]].reset_index(drop=True))
    print(f"Beregner LiDAR-højder for {len(d)} litra ...")
    h = pd.DataFrame([lidar_hoejder(r) for r in d.itertuples()])
    d = pd.concat([d, h], axis=1).dropna(subset=MAAL)
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    if args.maks_afvig is not None:
        scenarie(d, args.maks_afvig)
        return
    suf = ""

    # 1) statistik pr. mål, kommune og art
    rows = []
    for m in MAAL:
        rows.append({"maal": m, "kommune": "alle", "art": "alle", **stats(d, m)})
        for k, g in d.groupby("kommune"):
            rows.append({"maal": m, "kommune": k, "art": "alle", **stats(g, m)})
            for a, ga in g.groupby("art_hoved"):
                if len(ga) >= 5:
                    rows.append({"maal": m, "kommune": k, "art": a, **stats(ga, m)})
    res = pd.DataFrame(rows)
    samlet = res[(res["kommune"] == "alle")].set_index("maal")
    bedst = samlet["rmse_m"].idxmin()

    # 2) fordeling og afvigere for det bedste mål
    d["diff_m"] = d[bedst] - d["hoejde_m"]
    d["klasse"] = pd.cut(d["diff_m"].abs(), KLASSER, labels=KLASSE_NAVNE, right=False)
    ford = (pd.crosstab(d["klasse"], d["kommune"], margins=True, margins_name="alle")
            .reindex(KLASSE_NAVNE + ["alle"]))
    ford_pct = (ford / ford.loc["alle"] * 100).round(1)
    afv = (d[d["diff_m"].abs() > AFVIG_M]
           .assign(abs_diff=lambda x: x["diff_m"].abs())
           .sort_values("abs_diff", ascending=False)
           [["bevoksning_id", "kommune", "plantage", "split", "art_hoved", "aargang",
             "hoejde_m", bedst, "diff_m"]])

    # 3) gem
    res.to_csv(paths.RESULTS / f"k01_hoejde{suf}.csv", index=False)
    pd.concat([ford.add_suffix("_antal"), ford_pct.add_suffix("_pct")], axis=1).to_csv(
        paths.RESULTS / f"k01_hoejde_fordeling{suf}.csv")
    afv.round(2).to_csv(paths.RESULTS / f"k01_hoejde_afvigere{suf}.csv", index=False)

    fig, axes = plt.subplots(1, len(MAAL), figsize=(5 * len(MAAL), 5), sharey=True)
    lim = [0, max(d["hoejde_m"].max(), d[MAAL].max().max()) + 2]
    for ax, m in zip(axes, MAAL):
        for k, farve in KOMMUNER:
            g = d[d["kommune"] == k]
            ax.scatter(g["hoejde_m"], g[m], s=6, alpha=0.4, color=farve, label=k)
        ax.plot(lim, lim, "k--", lw=1, label="1:1")
        s = samlet.loc[m]
        ax.set_title(f"{m}: r={s['r']:.2f}, bias={s['bias_m']:+.1f} m, RMSE={s['rmse_m']:.1f} m", fontsize=10)
        ax.set_xlabel("Tabelhøjde (m)")
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    axes[0].set_ylabel("LiDAR-højde (m)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(paths.FIGURES / f"k01_hoejde{suf}.png", dpi=150, bbox_inches="tight", pad_inches=0.1)

    # 4) rapport
    print()
    print("Samlet pr. LiDAR-mål (positiv bias = LiDAR højere end tabel):")
    print(samlet[["n", "r", "bias_m", "rmse_m", "andel_under_1m"]].round(2).to_string())
    print(f"\nBedste mål (mindst RMSE): {bedst}")
    print()
    print(res[(res["maal"] == bedst) & (res["kommune"] != "alle")]
          [["kommune", "art", "n", "r", "bias_m", "rmse_m"]].round(2).to_string(index=False))
    print()
    print(f"Afvigelse mellem tabel og {bedst} (antal / %):")
    print(pd.concat([ford, ford_pct.add_suffix(" %")], axis=1).to_string())
    print(f"\n{len(afv)} bevoksninger afviger mere end {AFVIG_M} m. De 10 største:")
    print(afv.head(10).round(1).to_string(index=False))
    print()
    print(f"Gemt: {paths.RESULTS / f'k01_hoejde{suf}.csv'}")
    print(f"Gemt: {paths.RESULTS / f'k01_hoejde_fordeling{suf}.csv'}")
    print(f"Gemt: {paths.RESULTS / f'k01_hoejde_afvigere{suf}.csv'}")
    print(f"Gemt: {paths.FIGURES / f'k01_hoejde{suf}.png'}")


if __name__ == "__main__":
    main()
