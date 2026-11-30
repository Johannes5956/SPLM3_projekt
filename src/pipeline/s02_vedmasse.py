"""Trin 2: vedmasse (m³/ha) for alle litra + tjek af, at kilderne er ens.

Læser:
    02data/interim/bevoksninger.gpkg                 fra s01
    02data/processed/Bevoksningsliste_samlet.xlsx    skovappens bevoksningsliste (Holstebro)

Skriver:
    02data/interim/bevoksninger_vedmasse.gpkg   som s01, plus vedmasse_m3ha, stamtal_ha,
                                                grundflade_m2ha, v_kilde og v_fejl
    03outputs/results/s02_konsistens.csv        Aarhus-formel vs. appens vedmasse pr. art
    03outputs/results/s02_aarhus_formel.csv     koefficienter for Aarhus-formlen

Holstebro: vedmasse, stamtal og grundflade tages direkte fra appens bevoksningsliste
(Excel) og lægges sammen over arterne i hver litra. Litra matches på plantage +
litra (fx "Råsted plantage" 1a <-> Raasted_plantage 1a). Er grundfladen over
MAX_GRUNDFLADE, er stamtal eller diameter tastet forkert i appen, og litraen får
ingen vedmasse. Årsagen står i v_fejl.

Aarhus: vedmassen er målt (fra s01) og ændres ikke.

Konsistenstjek: log V ~ log H + log D + art fittes på Aarhus og bruges på
Holstebro. Er forskellen til appens vedmasse lille, måler de to kilder det samme.

Kræver openpyxl (pip install openpyxl) for at læse Excel-filen.

Kør med ▷ i VS Code, eller fra projektmappen:  python -m src.pipeline.s02_vedmasse
"""

import re

import geopandas as gpd
import numpy as np
import pandas as pd

import sys
from pathlib import Path

# Gør det muligt også at køre filen direkte (▷ i VS Code), ikke kun med python -m
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import paths
from src.arter import ARTSGRUPPER

MAX_GRUNDFLADE = 60.0     # m²/ha. Over dette er stamtal eller D næsten sikkert tastet forkert
N_FOLDS = 5
SEED = 0


# ------------------------------------------------------------------ Holstebro
def norm(navn):
    """Ens stavning af plantagenavne: 'Råsted plantage' == 'Raasted_plantage'."""
    s = str(navn).lower().replace("ø", "oe").replace("å", "aa").replace("æ", "ae").replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


def excel_vedmasse():
    """Appens bevoksningsliste summeret pr. plantage+litra.

    Returnerer DataFrame indekseret på nøglen "<plantage>|<litra>" med kolonnerne
    vedmasse_m3ha, stamtal_ha og grundflade_m2ha (summer over arterne).
    """
    d = pd.read_excel(paths.HOLSTEBRO_EXCEL, sheet_name=0)
    d.columns = [str(c).strip() for c in d.columns]

    def tal(kol):
        return pd.to_numeric(d[kol].astype(str).str.replace(",", ".").str.strip(), errors="coerce")

    d["V"] = tal("Vedmasse [m3/ha]")
    d["N"] = tal("Stamtal [/ha]")
    d["G"] = tal("Grundfladeareal [m2/ha]")
    d["key"] = d["Kort"].map(norm) + "|" + d["Litra / Titel"].astype(str).str.strip().str.lower()

    def total(x):
        return x.sum(min_count=1)

    return d.groupby("key").agg(vedmasse_m3ha=("V", total), stamtal_ha=("N", total),
                                grundflade_m2ha=("G", total))


def holstebro_vedmasse(bev):
    """Sæt vedmasse, stamtal, grundflade, v_kilde og v_fejl på Holstebros litra."""
    excel = excel_vedmasse()
    is_h = bev["kommune"] == "holstebro"
    litra = bev.loc[is_h, "litra"].str.replace(r"_\d+$", "", regex=True).str.lower()
    key = bev.loc[is_h, "plantage"].map(norm) + "|" + litra

    fundet = key.isin(excel.index)
    if (~fundet).any():
        print(f"Advarsel: {int((~fundet).sum())} Holstebro-litra findes ikke i Excel-filen, "
              f"fx {key[~fundet].head(3).tolist()}")
    for col in ["vedmasse_m3ha", "stamtal_ha", "grundflade_m2ha"]:
        bev.loc[is_h, col] = key.map(excel[col]).to_numpy()

    bev.loc[is_h, "v_fejl"] = None
    bev.loc[is_h & ~bev.index.isin(key[fundet].index), "v_fejl"] = "ikke i Excel"
    bev.loc[is_h & bev["v_fejl"].isna() & bev["vedmasse_m3ha"].isna(), "v_fejl"] = "ingen vedmasse i Excel"
    urealistisk = is_h & bev["v_fejl"].isna() & (bev["grundflade_m2ha"] > MAX_GRUNDFLADE)
    bev.loc[urealistisk, "v_fejl"] = "grundflade urealistisk"
    bev.loc[is_h & bev["v_fejl"].notna(), "vedmasse_m3ha"] = np.nan
    bev.loc[is_h & bev["vedmasse_m3ha"].notna(), "v_kilde"] = "app"
    return bev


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

    # 1) Holstebro: vedmasse fra appens bevoksningsliste
    bev = holstebro_vedmasse(bev)
    is_h = bev["kommune"] == "holstebro"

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
