"""Trin 2: vedmasse (m³/ha) for alle bevoksninger + tjek af, at kilderne er ens.

Læser (laves af trin 1):
    02data/interim/bevoksninger.gpkg
    02data/interim/bevoksning_arter.csv

Skriver:
    02data/interim/bevoksninger_vedmasse.gpkg   som trin 1, men med vedmasse for Holstebro
                                                + grundflade_m2ha og v_fejl (årsag til manglende V)
    03outputs/results/s02_konsistens.csv        Aarhus-formel vs. app-formel pr. artsgruppe
    03outputs/results/s02_aarhus_formel.csv     koefficienter for Aarhus-formlen

Holstebro: vedmassen beregnes som i skovappen, for hver art i bevoksningen:
    V_art = stamtal/ha * pi/4 * (D/100)^2 * H * FORMTAL
    V     = summen over arterne
FORMTAL er regnet baglæns fra appens egne tal (Ryde plantage 3d: ædelgran 0,519,
lærk 0,515, rødgran 0,516, birk 0,512). Mangler stamtal, D eller H for bare én
art, får bevoksningen ingen vedmasse, så den ikke bliver for lav. Det samme gælder,
hvis blandingsprocenterne ikke summer til ca. 100, eller hvis grundfladen er over
MAX_GRUNDFLADE (fx 3460 lærk/ha med D 34 cm), fordi tallene så er tastet forkert.

Aarhus: vedmassen er målt (fra trin 1) og ændres ikke.

Konsistenstjek: log V ~ log H + log D + art fittes på Aarhus og bruges på
Holstebro. Er forskellen til app-formlen lille, måler de to kilder det samme.

Kør med ▷ i VS Code, eller fra projektmappen:  python -m src.pipeline.s02_vedmasse
"""

import geopandas as gpd
import numpy as np
import pandas as pd

import sys
from pathlib import Path

# Gør det muligt også at køre filen direkte (▷ i VS Code), ikke kun med python -m
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import paths
from src.arter import ARTSGRUPPER

FORMTAL = 0.515
MAX_GRUNDFLADE = 60.0     # m²/ha. Over dette er stamtal eller D næsten sikkert tastet forkert
MIX_INTERVAL = (90, 110)  # blandingsprocenterne skal summe til ca. 100
N_FOLDS = 5
SEED = 0


# ------------------------------------------------------------------ Holstebro
def app_vedmasse(arter):
    """Vedmasse pr. bevoksning med app-formlen + årsag, hvis den ikke kan bruges.

    Returnerer en DataFrame indekseret på bevoksning_id med kolonnerne
    vedmasse_m3ha, grundflade_m2ha, mix_sum og v_fejl (tom = ok).
    """
    h = arter[arter["bevoksning_id"].str.startswith("holstebro|")].copy()
    h["g_art"] = h["stamtal_raw"] * np.pi / 4 * (h["diameter_cm"] / 100) ** 2
    h["v_art"] = h["g_art"] * h["hoejde_m"] * FORMTAL

    def all_or_nan(x):
        return x.sum() if x.notna().all() else np.nan

    out = h.groupby("bevoksning_id").agg(
        vedmasse_m3ha=("v_art", all_or_nan),
        grundflade_m2ha=("g_art", all_or_nan),
        mix_sum=("mix", "sum"),
    )
    out["v_fejl"] = None
    out.loc[out["vedmasse_m3ha"].isna(), "v_fejl"] = "mangler stamtal/D/H"
    lo, hi = MIX_INTERVAL
    out.loc[out["v_fejl"].isna() & ~out["mix_sum"].between(lo, hi), "v_fejl"] = "blanding summer ikke til 100"
    out.loc[out["v_fejl"].isna() & (out["grundflade_m2ha"] > MAX_GRUNDFLADE), "v_fejl"] = "grundflade urealistisk"
    out.loc[out["v_fejl"].notna(), "vedmasse_m3ha"] = np.nan
    return out


# ------------------------------------------------------------------ Aarhus-formel
def design(df, arts):
    """Designmatrix: 1, log H, log D og dummy pr. art (første art er reference)."""
    X = [np.ones(len(df)), np.log(df["hoejde_m"]), np.log(df["diameter_cm"])]
    X += [(df["art_hoved"] == a).astype(float) for a in arts[1:]]
    return np.column_stack(X)


def fit(df, arts):
    X, y = design(df, arts), np.log(df["vedmasse_m3ha"].to_numpy())
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    smear = np.mean(np.exp(y - X @ beta))          # Duan: retter bias ved exp()
    return beta, smear


def predict(df, arts, beta, smear):
    return np.exp(design(df, arts) @ beta) * smear


def metrics(pred, true):
    err = pred - true
    rmse = np.sqrt(np.mean(err ** 2))
    return {"n": len(true), "rmse": rmse, "rrmse_%": 100 * rmse / true.mean(),
            "bias_%": 100 * err.mean() / true.mean(),
            "r2": 1 - np.sum(err ** 2) / np.sum((true - true.mean()) ** 2)}


def group_cv(df, arts):
    """Krydsvalidering hvor hele afdelinger holdes ude ad gangen."""
    afd = df["bevoksning_id"].str.extract(r"aarhus\|(\d+)")[0]
    groups = np.array(afd.unique(), dtype=object)
    np.random.default_rng(SEED).shuffle(groups)
    pred = np.full(len(df), np.nan)
    for k in range(N_FOLDS):
        test = afd.isin(groups[k::N_FOLDS]).to_numpy()
        beta, smear = fit(df[~test], arts)
        pred[test] = predict(df[test], arts, beta, smear)
    return pred


# ------------------------------------------------------------------ main
def main():
    bev = gpd.read_file(paths.BEVOKSNINGER, layer="bevoksninger")
    arter = pd.read_csv(paths.BEVOKSNING_ARTER)

    # 1) Holstebro: vedmasse med app-formlen
    app = app_vedmasse(arter)
    is_h = bev["kommune"] == "holstebro"
    for col in ["vedmasse_m3ha", "grundflade_m2ha", "v_fejl"]:
        bev.loc[is_h, col] = bev.loc[is_h, "bevoksning_id"].map(app[col])
    bev.loc[is_h & bev["vedmasse_m3ha"].notna(), "v_kilde"] = "beregnet"

    # 2) Aarhus-formel og konsistenstjek
    need = ["hoejde_m", "diameter_cm", "vedmasse_m3ha"]
    ok = bev[need].notna().all(axis=1) & (bev[need] > 0).all(axis=1)
    aar = bev[ok & (bev["kommune"] == "aarhus")].reset_index(drop=True)
    hol = bev[ok & is_h].reset_index(drop=True)
    arts = [a for a in ARTSGRUPPER if (aar["art_hoved"] == a).any()]
    hol = hol[hol["art_hoved"].isin(arts)].reset_index(drop=True)

    cv_pred = group_cv(aar, arts)
    beta, smear = fit(aar, arts)
    hol_pred = predict(hol, arts, beta, smear)

    rows = [{"sammenligning": "Aarhus CV (formel vs. målt)", "art": "alle",
             **metrics(cv_pred, aar["vedmasse_m3ha"].to_numpy())},
            {"sammenligning": "Holstebro (Aarhus-formel vs. app)", "art": "alle",
             **metrics(hol_pred, hol["vedmasse_m3ha"].to_numpy())}]
    for a in arts:
        m = (hol["art_hoved"] == a).to_numpy()
        if m.sum() >= 5:
            rows.append({"sammenligning": "Holstebro (Aarhus-formel vs. app)", "art": a,
                         **metrics(hol_pred[m], hol.loc[m, "vedmasse_m3ha"].to_numpy())})
    konsistens = pd.DataFrame(rows)

    coef = pd.DataFrame({"led": ["konstant", "log_hoejde", "log_diameter"]
                         + [f"art_{a}" for a in arts[1:]], "koefficient": beta})
    coef.loc[len(coef)] = ["smearing", smear]

    # 3) gem
    bev.to_file(paths.BEVOKSNINGER_V, layer="bevoksninger", driver="GPKG", mode="w")
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    konsistens.to_csv(paths.RESULTS / "s02_konsistens.csv", index=False)
    coef.to_csv(paths.RESULTS / "s02_aarhus_formel.csv", index=False)

    # 4) rapport
    print(f"Formtal: {FORMTAL}")
    print(bev.groupby(["kommune", "v_kilde"], dropna=False).size().rename("bevoksninger").to_string())
    print()
    print("Holstebro uden vedmasse, årsag:")
    print(bev.loc[is_h, "v_fejl"].value_counts().to_string())
    print()
    print("Vedmasse m³/ha, percentiler 5/25/50/75/95:")
    for k, d in bev.groupby("kommune"):
        print(f"  {k:9s}", np.percentile(d["vedmasse_m3ha"].dropna(), [5, 25, 50, 75, 95]).round(0))
    print()
    print("Aarhus-formel (log V = ...):")
    print(coef.round(3).to_string(index=False))
    print()
    print("Konsistens:")
    print(konsistens.round(2).to_string(index=False))
    print()
    print(f"Gemt: {paths.BEVOKSNINGER_V}")
    print(f"Gemt: {paths.RESULTS / 's02_konsistens.csv'}")
    print(f"Gemt: {paths.RESULTS / 's02_aarhus_formel.csv'}")


if __name__ == "__main__":
    main()
