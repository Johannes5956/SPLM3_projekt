"""Trin 5: ortofotobånd pr. LiDAR-punkt + test af vinduesstørrelse.

Læser (ændres ikke):
    02data/dataset/punktskyer/.../<litra>.npz     fra s03
    02data/interim/punktskyer_status.csv          fra s03 (hvilke litra har en punktsky)
    02data/raw/orto/*_1km_<N>_<E>.tif             4 bånd (R, G, B, NIR), 12,5 cm
    02data/interim/splits.csv                     fra s04 (kun train + val bruges til testen)
    02data/interim/bevoksninger_vedmasse.gpkg     fra s02 (vedmasse til testen)
    01configs/baandkombinationer.csv              formler for indeks (NDVI osv.)

Skriver:
    02data/dataset/punktskyer/.../<litra>_baand.npz   pr. punkt og vindue: w1, w3, w5 = [N, 4]
                                                      uint8 (R,G,B,NIR), samme rækkefølge som
                                                      punkterne i <litra>.npz
    02data/dataset/punktskyer/valgt_vindue.json       det vindue, der bruges videre
    03outputs/results/s05_vindue.csv         resultat af vinduestesten

Del 1 - bånd pr. punkt:
    For hvert punkt læses de 4 bånd som middel i et vindue x vindue pixels omkring
    punktet, for hvert vindue i VINDUER. 1 = kun pixlen selv. Kombinationerne
    (NDVI osv.) gemmes ikke; de regnes ud fra CSV'en, når data bruges.

Del 2 - vælg vindue:
    For hver bevoksning i train + val regnes middel og spredning af hver
    kombination for punkter over KRONE_HOEJDE m. En ridge-regression forudsiger
    log(vedmasse) ud fra LiDAR-højder + disse tal, med krydsvalidering hvor hele
    områder holdes ude. Vinduet med mindst fejl vælges; er flere inden for
    TOLERANCE af den bedste, vælges det mindste. "kun LiDAR" er med som reference,
    så man kan se, hvad båndene tilfører.

Allerede lavede filer springes over. Slet *_baand.npz-filerne for at lave dem igen
(fx hvis VINDUER ændres).

Kør med ▷ i VS Code, eller fra projektmappen:  python -m src.pipeline.s05_baand
"""

import sys
from pathlib import Path

# Gør det muligt også at køre filen direkte (▷ i VS Code), ikke kun med python -m
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import re
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from src import baand, paths, stier

VINDUER = [1, 3, 5]
BLOK = 1024                 # pixels; punkter behandles i blokke for at spare hukommelse
KRONE_HOEJDE = 2.0          # m; punkter over dette tæller som krone i vinduestesten
MIN_KRONE_PUNKTER = 50
N_FOLDS = 5
RIDGE = 1.0
TOLERANCE = 0.01            # 1 %: inden for dette vælges det mindste vindue
ORTO = re.compile(r"_1km_(\d+)_(\d+)\.tif$", re.IGNORECASE)


# ------------------------------------------------------------------ del 1: bånd pr. punkt
def orto_fliser():
    out = {}
    for p in paths.ORTO_DIR.glob("*.tif"):
        m = ORTO.search(p.name)
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = p
    return out


def box_mean(img, w):
    """Middel i et w x w-vindue for hver pixel (kanter forlænges). img: [b, h, w]."""
    if w == 1:
        return img.astype(np.float32)
    r = w // 2
    p = np.pad(img.astype(np.int64), ((0, 0), (r, r), (r, r)), mode="edge")
    c = np.pad(p.cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))
    s = c[:, w:, w:] - c[:, :-w, w:] - c[:, w:, :-w] + c[:, :-w, :-w]
    return (s / (w * w)).astype(np.float32)


def sample_stand(X, Y, fliser):
    """Bånd for alle punkter i én bevoksning. Returnerer {w: [N,4] uint8}, har_orto [N]."""
    n = len(X)
    out = {w: np.zeros((n, 4), np.uint8) for w in VINDUER}
    har = np.zeros(n, bool)
    tn, te = (Y // 1000).astype(int), (X // 1000).astype(int)
    pad = max(VINDUER) // 2

    for (a, b) in set(zip(tn, te)):
        idx_t = np.flatnonzero((tn == a) & (te == b))
        if (a, b) not in fliser:
            continue
        with rasterio.open(fliser[(a, b)]) as src:
            inv = ~src.transform
            col, row = inv * (X[idx_t], Y[idx_t])
            row = np.clip(np.floor(row).astype(int), 0, src.height - 1)
            col = np.clip(np.floor(col).astype(int), 0, src.width - 1)
            for key in set(zip(row // BLOK, col // BLOK)):
                m = (row // BLOK == key[0]) & (col // BLOK == key[1])
                rr, cc, idx = row[m], col[m], idx_t[m]
                r0, c0 = max(rr.min() - pad, 0), max(cc.min() - pad, 0)
                r1, c1 = min(rr.max() + pad + 1, src.height), min(cc.max() + pad + 1, src.width)
                img = src.read([1, 2, 3, 4], window=Window(c0, r0, c1 - c0, r1 - r0))
                for w in VINDUER:
                    v = box_mean(img, w)[:, rr - r0, cc - c0].T
                    out[w][idx] = np.clip(np.rint(v), 0, 255).astype(np.uint8)
                har[idx] = True
    return out, har


def del1(ok, fliser):
    todo = [r for r in ok.itertuples() if not stier.baand_pr_punkt(r).exists()]
    print(f"Del 1: {len(ok)} bevoksninger, {len(ok) - len(todo)} allerede lavet, {len(todo)} skal laves")
    t0, mangler = time.time(), 0
    for i, r in enumerate(todo, 1):
        with np.load(stier.punktsky(r)) as d:
            X = d["xyz"][:, 0].astype(np.float64) + d["centrum"][0]
            Y = d["xyz"][:, 1].astype(np.float64) + d["centrum"][1]
        v, har = sample_stand(X, Y, fliser)
        mangler += int((~har).sum())
        np.savez_compressed(stier.baand_pr_punkt(r), har_orto=har, vinduer=np.array(VINDUER),
                            **{f"w{w}": v[w] for w in VINDUER})
        if i % 100 == 0 or i == len(todo):
            print(f"  [{i}/{len(todo)}] {time.time() - t0:.0f}s")
    if mangler:
        print(f"  Advarsel: {mangler} punkter lå uden for de ortofotos, der findes (sat til 0)")


# ------------------------------------------------------------------ del 2: vælg vindue
def stand_features(row, komb):
    """LiDAR-features og bånd-features pr. vindue for én litra."""
    with np.load(stier.punktsky(row)) as d:
        z = d["xyz"][:, 2]
    with np.load(stier.baand_pr_punkt(row)) as b:
        bands = {w: b[f"w{w}"] for w in VINDUER}
        har = b["har_orto"]
    if har.sum() < MIN_KRONE_PUNKTER:
        return None                          # (næsten) intet ortofoto under litraen
    krone = (z >= KRONE_HOEJDE) & har
    if krone.sum() < MIN_KRONE_PUNKTER:
        krone = har
    lidar = {"h_p95": np.percentile(z, 95), "h_mean": z.mean(),
             "kronedaekke": (z >= KRONE_HOEJDE).mean()}
    per_w = {}
    for w in VINDUER:
        k = baand.beregn(bands[w][krone], komb)
        per_w[w] = {**{f"{c}_mean": k[c].mean() for c in k}, **{f"{c}_std": k[c].std() for c in k}}
    return lidar, per_w


def group_folds(groups):
    """Fast fordeling af grupper (områder) på N_FOLDS folds."""
    g = np.array(sorted(set(groups)), dtype=object)
    np.random.default_rng(0).shuffle(g)
    fold = {name: i % N_FOLDS for i, name in enumerate(g)}
    return np.array([fold[x] for x in groups])


def cv_rrmse(X, y_log, folds):
    """Ridge med standardisering; returnerer rRMSE (%) på vedmasse-skala."""
    pred = np.zeros(len(y_log))
    for k in range(N_FOLDS):
        tr, te = folds != k, folds == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = np.column_stack([np.ones(tr.sum()), (X[tr] - mu) / sd])
        reg = RIDGE * np.eye(A.shape[1]); reg[0, 0] = 0
        beta = np.linalg.solve(A.T @ A + reg, A.T @ y_log[tr])
        smear = np.mean(np.exp(y_log[tr] - A @ beta))
        At = np.column_stack([np.ones(te.sum()), (X[te] - mu) / sd])
        pred[te] = np.exp(At @ beta) * smear
    y = np.exp(y_log)
    return 100 * np.sqrt(np.mean((pred - y) ** 2)) / y.mean()


def del2(ok):
    splits = pd.read_csv(paths.SPLIT_TABEL)
    d = ok.merge(splits[["bevoksning_id", "split", "omraade_split"]], on="bevoksning_id")
    d = d[d["split"].isin(["train", "val"]) & (d["vedmasse_m3ha"] > 0)].reset_index(drop=True)
    print(f"Del 2: vinduestest på {len(d)} bevoksninger i train + val "
          f"({d['omraade_split'].nunique()} områder)")

    komb = baand.load()
    lidar_rows, w_rows, brugt = [], {w: [] for w in VINDUER}, []
    for i, r in enumerate(d.itertuples()):
        f = stand_features(r, komb)
        if f is None:
            continue
        lidar, per_w = f
        brugt.append(i)
        lidar_rows.append(lidar)
        for w in VINDUER:
            w_rows[w].append(per_w[w])
    if len(brugt) < len(d):
        print(f"  {len(d) - len(brugt)} litra uden ortofoto er sprunget over")
    d = d.iloc[brugt].reset_index(drop=True)
    L = pd.DataFrame(lidar_rows).to_numpy(float)
    y_log = np.log(d["vedmasse_m3ha"].to_numpy())
    folds = group_folds(d["omraade_split"].to_numpy())

    res = [{"vindue": "kun LiDAR", "pixels": 0, "meter": 0.0, "rrmse_%": cv_rrmse(L, y_log, folds)}]
    for w in VINDUER:
        X = np.column_stack([L, pd.DataFrame(w_rows[w]).to_numpy(float)])
        res.append({"vindue": f"{w}x{w}", "pixels": w, "meter": w * 0.125,
                    "rrmse_%": cv_rrmse(X, y_log, folds)})
    res = pd.DataFrame(res)

    kand = res[res["pixels"] > 0]
    bedst = kand["rrmse_%"].min()
    valgt = int(kand[kand["rrmse_%"] <= bedst * (1 + TOLERANCE)]["pixels"].min())
    res["valgt"] = res["pixels"] == valgt
    res.to_csv(paths.RESULTS / "s05_vindue.csv", index=False)
    paths.VALGT_VINDUE.write_text(json.dumps({
        "vindue": valgt,
        "kriterium": f"mindste rRMSE for log(vedmasse) med {N_FOLDS}-fold CV pr. område "
                     f"(train+val); inden for {TOLERANCE:.0%} vælges mindste vindue",
        "rrmse_pct": {r.vindue: round(r._4, 2) for r in res.itertuples()},
        "n_bevoksninger": len(d),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print(res.round(2).to_string(index=False))
    print(f"\nValgt vindue: {valgt}x{valgt} ({valgt * 0.125:.3f} m)")


# ------------------------------------------------------------------ main
def main():
    status = pd.read_csv(paths.PUNKTSKY_STATUS)
    bev = gpd.read_file(paths.BEVOKSNINGER_V, layer="bevoksninger")
    ok = (bev[["bevoksning_id", "kommune", "plantage", "litra", "vedmasse_m3ha"]]
          .merge(status.loc[status["status"] == "ok", ["bevoksning_id"]], on="bevoksning_id"))
    del1(ok, orto_fliser())
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    del2(ok)
    print(f"\nGemt: *_baand.npz i {paths.PUNKTSKYER}")
    print(f"Gemt: {paths.VALGT_VINDUE}")
    print(f"Gemt: {paths.RESULTS / 's05_vindue.csv'}")


if __name__ == "__main__":
    main()
