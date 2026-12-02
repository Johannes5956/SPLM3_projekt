"""Kontrol 1: passer LiDAR-højden med tabellens højde?

Ændrer ingen data; laver kun tal og en figur.

Læser:
    02data/dataset/punktskyer/.../<litra>.npz     fra s03
    02data/interim/punktskyer_status.csv          fra s03
    02data/interim/bevoksninger_vedmasse.gpkg     fra s02 (tabelhøjden: hoejde_m)

Skriver:
    03outputs/results/k01_hoejde.csv            r, bias og RMSE pr. LiDAR-mål, kommune og art
    03outputs/results/k01_hoejde_fordeling.csv  hvor mange der afviger <1, 1-3, 3-5, >5 m
    03outputs/results/k01_hoejde_afvigere.csv   bevoksninger, der afviger mere end AFVIG_M
    03outputs/figures/k01_hoejde.png            tabel mod LiDAR, med 1:1-linje

LiDAR-mål (kun punkter over KRONE_HOEJDE m):
    p95, p99     percentiler af højderne
    tophoejde    gennemsnit af højeste punkt i hver CELLE x CELLE m-celle

Positiv bias = LiDAR er højere end tabellen. Det forventes, fordi træerne er
vokset, siden tabellen blev registreret.

Kør med ▷ i VS Code, eller fra projektmappen:  python -m src.kontrol.k01_hoejde
"""

import sys
from pathlib import Path

# Gør det muligt også at køre filen direkte (▷ i VS Code), ikke kun med python -m
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import paths, stier

AFVIG_M = 1.0               # grænse for afviger-listen (m)
KRONE_HOEJDE = 2.0          # m
CELLE = 10.0                # m, til tophøjde
MAAL = ["p95", "p99", "tophoejde"]
KLASSER = [0, 1, 3, 5, np.inf]
KLASSE_NAVNE = ["under 1 m", "1-3 m", "3-5 m", "over 5 m"]


def lidar_hoejder(row):
    with np.load(stier.punktsky(row)) as d:
        xyz = d["xyz"]
    v = xyz[xyz[:, 2] >= KRONE_HOEJDE]
    if len(v) < 10:
        return {m: np.nan for m in MAAL}
    cx = np.floor(v[:, 0] / CELLE).astype(np.int64)
    cy = np.floor(v[:, 1] / CELLE).astype(np.int64)
    celle = pd.Series(v[:, 2]).groupby([cx, cy]).max()
    return {"p95": float(np.percentile(v[:, 2], 95)),
            "p99": float(np.percentile(v[:, 2], 99)),
            "tophoejde": float(celle.mean())}


def stats(d, maal):
    diff = d[maal] - d["hoejde_m"]
    return {"n": len(d), "r": d[[maal, "hoejde_m"]].corr().iloc[0, 1],
            "bias_m": diff.mean(), "rmse_m": np.sqrt((diff ** 2).mean()),
            "andel_under_1m": (diff.abs() < 1).mean()}


def main():
    status = pd.read_csv(paths.PUNKTSKY_STATUS)
    bev = gpd.read_file(paths.BEVOKSNINGER_V, layer="bevoksninger")
    d = (bev[["bevoksning_id", "kommune", "omraade", "plantage", "litra", "art_hoved",
              "hoejde_m", "aargang"]]
         .merge(status.loc[status["status"] == "ok", ["bevoksning_id"]], on="bevoksning_id"))
    d = d[d["hoejde_m"].notna()].reset_index(drop=True)
    print(f"Beregner LiDAR-højder for {len(d)} bevoksninger ...")
    h = pd.DataFrame([lidar_hoejder(r) for r in d.itertuples()])
    d = pd.concat([d, h], axis=1).dropna(subset=MAAL)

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
           [["bevoksning_id", "kommune", "omraade", "art_hoved", "aargang",
             "hoejde_m", bedst, "diff_m"]])

    # 3) gem
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    res.to_csv(paths.RESULTS / "k01_hoejde.csv", index=False)
    pd.concat([ford.add_suffix("_antal"), ford_pct.add_suffix("_pct")], axis=1).to_csv(
        paths.RESULTS / "k01_hoejde_fordeling.csv")
    afv.round(2).to_csv(paths.RESULTS / "k01_hoejde_afvigere.csv", index=False)

    fig, axes = plt.subplots(1, len(MAAL), figsize=(5 * len(MAAL), 5), sharey=True)
    lim = [0, max(d["hoejde_m"].max(), d[MAAL].max().max()) + 2]
    for ax, m in zip(axes, MAAL):
        for k, farve in [("aarhus", "#1f77b4"), ("holstebro", "#d62728")]:
            g = d[d["kommune"] == k]
            ax.scatter(g["hoejde_m"], g[m], s=6, alpha=0.4, color=farve, label=k)
        ax.plot(lim, lim, "k--", lw=1, label="1:1")
        s = samlet.loc[m]
        ax.set_title(f"{m}: r={s['r']:.2f}, bias={s['bias_m']:+.1f} m, RMSE={s['rmse_m']:.1f} m",
                     fontsize=10)
        ax.set_xlabel("Tabelhøjde (m)")
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    axes[0].set_ylabel("LiDAR-højde (m)")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(paths.FIGURES / "k01_hoejde.png", dpi=150, bbox_inches="tight", pad_inches=0.1)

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
    print(f"Gemt: {paths.RESULTS / 'k01_hoejde.csv'}")
    print(f"Gemt: {paths.RESULTS / 'k01_hoejde_fordeling.csv'}")
    print(f"Gemt: {paths.RESULTS / 'k01_hoejde_afvigere.csv'}")
    print(f"Gemt: {paths.FIGURES / 'k01_hoejde.png'}")


if __name__ == "__main__":
    main()
