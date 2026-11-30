"""Trin 3: punktsky pr. bevoksning med højde over terræn.

Læser (ændres ikke):
    02data/interim/bevoksninger_vedmasse.gpkg   polygonerne fra trin 2
    02data/raw/lidar/PUNKTSKY_1km_<N>_<E>.laz   DHM-punktsky, EPSG:25832

Skriver:
    02data/dataset/punktskyer/<kommune>/<plantage>/<litra>.npz   én fil pr. litra
    02data/interim/punktskyer_status.csv         antal punkter og status pr. litra

Fremgangsmåde for hver 1 km-flise:
    1. Læs flisen i bidder og behold klasse 2 (terræn) og 3-5 (vegetation).
    2. Lav en terrænmodel (DTM) på 1 m-grid ud fra terrænpunkterne og fyld huller.
    3. Højde over terræn = z - DTM. Punkter under -1 m eller over 60 m er støj.
    4. Fordel punkterne på de bevoksninger, de ligger inden i.
Til sidst samles hver bevoksnings dele fra flere fliser i én .npz.

Indhold i hver .npz:
    xyz            float32 [N,3]  x, y relativt til bevoksningens centrum (m), z = højde over terræn
    intensity      uint16  [N]
    return_number, number_of_returns, classification   uint8 [N]
    rgb            uint8   [N,3]  farve fra punktskyen (0-255)
    n_total        antal punkter før evt. udtynding til MAX_PUNKTER
    areal_ha, centrum

Bevoksninger, hvor en nødvendig flise mangler eller står under
lidar_fliser_udeluk i 01configs/omraader.yaml, springes over (status i punktskyer_status.csv),
så der aldrig gemmes halve punktskyer. Allerede lavede filer springes over;
slet en .npz (eller hele mappen) for at lave den igen.

Kør med ▷ i VS Code, eller fra projektmappen:  python -m src.pipeline.s03_punktskyer
"""

import re
import shutil
import time

import geopandas as gpd
import laspy
import numpy as np
import pandas as pd
import shapely

import sys
from pathlib import Path

# Gør det muligt også at køre filen direkte (▷ i VS Code), ikke kun med python -m
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import omraader, paths, stier

KLASSER = (2, 3, 4, 5)          # terræn, lav, mellem og høj vegetation
DTM_CELLE = 1.0                 # m
MIN_HOEJDE, MAX_HOEJDE = -1.0, 60.0
MAX_PUNKTER = 200_000           # tilfældig udtynding af meget store bevoksninger
CHUNK = 5_000_000
SEED = 0
TILE = re.compile(r"PUNKTSKY_1km_(\d+)_(\d+)\.laz$", re.IGNORECASE)

PARTS = paths.INTERIM / "punktskyer_dele"      # midlertidige dele; slettes til sidst
FIELDS = ["x", "y", "z", "intensity", "return_number", "number_of_returns",
          "classification", "red", "green", "blue"]


def safe_name(bev_id):
    return re.sub(r"[^0-9A-Za-zÆØÅæøå_-]+", "_", bev_id).strip("_")


def tiles_for(geom):
    """De 1 km-fliser (N, E i km), som polygonen faktisk overlapper."""
    x0, y0, x1, y1 = geom.bounds
    return {(n, e) for n in range(int(y0 // 1000), int(y1 // 1000) + 1)
            for e in range(int(x0 // 1000), int(x1 // 1000) + 1)
            if geom.intersects(shapely.box(e * 1000, n * 1000, e * 1000 + 1000, n * 1000 + 1000))}


# ------------------------------------------------------------------ læsning af flise
def read_tile(path):
    """Alle punkter i klasse 2-5 som dict af numpy-arrays."""
    parts = {k: [] for k in FIELDS}
    with laspy.open(path) as f:
        for pts in f.chunk_iterator(CHUNK):
            keep = np.isin(np.asarray(pts.classification), KLASSER)
            for k in FIELDS:
                parts[k].append(np.asarray(getattr(pts, k))[keep])
    return {k: np.concatenate(v) for k, v in parts.items()}


def dtm(x, y, z, x0, y0, size=1000.0, cell=DTM_CELLE):
    """Terrænhøjde pr. celle (middel af terrænpunkter). Huller fyldes fra naboceller."""
    n = int(size / cell)
    ix = np.clip(((x - x0) / cell).astype(int), 0, n - 1)
    iy = np.clip(((y - y0) / cell).astype(int), 0, n - 1)
    s = np.zeros((n, n)); c = np.zeros((n, n))
    np.add.at(s, (iy, ix), z); np.add.at(c, (iy, ix), 1)
    grid = np.where(c > 0, s / np.maximum(c, 1), np.nan)

    for _ in range(200):                       # fyld huller udefra og ind
        hole = np.isnan(grid)
        if not hole.any():
            break
        p = np.pad(grid, 1, constant_values=np.nan)
        nb = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
        cnt = (~np.isnan(nb)).sum(0)
        fill = np.nansum(nb, 0) / np.maximum(cnt, 1)
        grid[hole & (cnt > 0)] = fill[hole & (cnt > 0)]
    return grid


def process_tile(path, n, e, stands):
    """Normalisér flisen og gem en del-fil for hver bevoksning, der har punkter i den."""
    pts = read_tile(path)
    x0, y0 = e * 1000.0, n * 1000.0
    ground = pts["classification"] == 2
    if ground.sum() < 100:
        raise ValueError(f"{path.name}: for få terrænpunkter ({ground.sum()})")
    grid = dtm(pts["x"][ground], pts["y"][ground], pts["z"][ground], x0, y0)

    ix = np.clip(((pts["x"] - x0) / DTM_CELLE).astype(int), 0, grid.shape[1] - 1)
    iy = np.clip(((pts["y"] - y0) / DTM_CELLE).astype(int), 0, grid.shape[0] - 1)
    hag = pts["z"] - grid[iy, ix]
    ok = (hag >= MIN_HOEJDE) & (hag <= MAX_HOEJDE)
    pts = {k: v[ok] for k, v in pts.items()}
    pts["z"] = np.clip(hag[ok], 0, None)

    written = 0
    for s in stands.itertuples():
        bx0, by0, bx1, by1 = s.geometry.bounds
        m = (pts["x"] >= bx0) & (pts["x"] <= bx1) & (pts["y"] >= by0) & (pts["y"] <= by1)
        if not m.any():
            continue
        idx = np.flatnonzero(m)
        inside = shapely.contains_xy(s.geometry, pts["x"][idx], pts["y"][idx])
        idx = idx[inside]
        if len(idx) == 0:
            continue
        np.savez(PARTS / f"{s.fil}__{n}_{e}.npz", **{k: v[idx] for k, v in pts.items()})
        written += 1
    return written


# ------------------------------------------------------------------ samling
def merge(stand, rng):
    """Saml del-filerne for én bevoksning til den endelige .npz."""
    parts = sorted(PARTS.glob(f"{stand.fil}__*.npz"))
    if not parts:
        return 0, 0
    data = [dict(np.load(p)) for p in parts]
    pts = {k: np.concatenate([d[k] for d in data]) for k in FIELDS}
    n_total = len(pts["x"])
    if n_total > MAX_PUNKTER:
        keep = np.sort(rng.choice(n_total, MAX_PUNKTER, replace=False))
        pts = {k: v[keep] for k, v in pts.items()}

    c = stand.geometry.centroid
    xyz = np.column_stack([pts["x"] - c.x, pts["y"] - c.y, pts["z"]]).astype(np.float32)
    rgb = np.column_stack([pts["red"], pts["green"], pts["blue"]])
    if rgb.max() > 255:                        # nogle filer gemmer farve i 16 bit
        rgb = rgb // 256
    ud = stier.punktsky(stand)
    ud.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ud,
        xyz=xyz,
        intensity=pts["intensity"].astype(np.uint16),
        return_number=pts["return_number"].astype(np.uint8),
        number_of_returns=pts["number_of_returns"].astype(np.uint8),
        classification=pts["classification"].astype(np.uint8),
        rgb=rgb.astype(np.uint8),
        n_total=n_total, areal_ha=stand.areal_ha, centrum=np.array([c.x, c.y]),
    )
    for p in parts:
        p.unlink()
    return len(xyz), n_total


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    bev = gpd.read_file(paths.BEVOKSNINGER_V, layer="bevoksninger")
    bev["fil"] = bev["bevoksning_id"].map(safe_name)
    assert bev["fil"].is_unique, "to bevoksninger får samme filnavn"
    bev["tiles"] = bev.geometry.apply(tiles_for)

    available = {}
    for p in paths.LIDAR_DIR.glob("*.laz"):
        m = TILE.search(p.name)
        if m and p.stat().st_size > 0:
            available[(int(m.group(1)), int(m.group(2)))] = p

    for t in omraader.load()["lidar_fliser_udeluk"]:
        if available.pop(t, None) is not None:
            print(f"Udelukket via omraader.yaml: flise {t[0]}_{t[1]}")
    bev["mangler"] = bev["tiles"].apply(lambda t: sorted(t - available.keys()))
    PARTS.mkdir(parents=True, exist_ok=True)
    done = bev.apply(lambda r: stier.punktsky(r).exists(), axis=1)
    todo = bev[~done & (bev["mangler"].str.len() == 0)]
    tiles = sorted(set().union(*todo["tiles"])) if len(todo) else []

    print(f"Bevoksninger: {len(bev)}  færdige: {done.sum()}  "
          f"mangler LiDAR: {(bev['mangler'].str.len() > 0).sum()}  skal laves: {len(todo)}")
    print(f"Fliser der skal læses: {len(tiles)}")

    for i, (n, e) in enumerate(tiles, 1):
        stands = todo[todo["tiles"].apply(lambda t: (n, e) in t)]
        t = time.time()
        w = process_tile(available[(n, e)], n, e, stands)
        print(f"[{i}/{len(tiles)}] {available[(n, e)].name}: {w} bevoksninger, {time.time() - t:.0f}s")

    rng = np.random.default_rng(SEED)
    counts = {}
    for s in todo.itertuples():
        counts[s.bevoksning_id] = merge(s, rng)
    if not any(PARTS.iterdir()):
        shutil.rmtree(PARTS)

    # index over alle bevoksninger (også tidligere kørsler)
    rows = []
    for s in bev.itertuples():
        f = stier.punktsky(s)
        if s.mangler:
            status, n_pts, n_tot = "mangler LiDAR: " + ";".join(f"{a}_{b}" for a, b in s.mangler), 0, 0
        elif f.exists():
            if s.bevoksning_id in counts:
                n_pts, n_tot = counts[s.bevoksning_id]
            else:
                with np.load(f) as d:
                    n_pts, n_tot = len(d["xyz"]), int(d["n_total"])
            status = "ok"
        else:
            status, n_pts, n_tot = "ingen punkter", 0, 0
        rows.append({"bevoksning_id": s.bevoksning_id,
                     "kommune": s.kommune, "n_punkter": n_pts, "n_total": n_tot,
                     "punkter_pr_m2": n_tot / (s.areal_ha * 10_000), "status": status})
    index = pd.DataFrame(rows)
    index.to_csv(paths.PUNKTSKY_STATUS, index=False)

    print()
    print(index.groupby(["kommune", index["status"].str.split(":").str[0]]).size().to_string())
    ok = index[index["status"] == "ok"]
    if len(ok):
        print("Punkter pr. m² (5/50/95 %):", np.percentile(ok["punkter_pr_m2"], [5, 50, 95]).round(1))
    print(f"Gemt: {paths.PUNKTSKYER}  ({time.time() - t0:.0f}s)")
    print(f"Gemt: {paths.PUNKTSKY_STATUS}")


if __name__ == "__main__":
    main()
