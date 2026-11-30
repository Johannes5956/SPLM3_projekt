"""Trin 6: ortofotoets 4 bånd klippet til hver litra, ét GeoTIFF pr. bånd.

Læser (ændres ikke):
    02data/interim/bevoksninger_vedmasse.gpkg   polygonerne (fra s02)
    02data/raw/orto/*_1km_<N>_<E>.tif           4 bånd (R, G, B, NIR), 12,5 cm

Skriver:
    02data/dataset/orto/<kommune>/<plantage>/<litra>_B1_R.tif
                                             <litra>_B2_G.tif
                                             <litra>_B3_B.tif
                                             <litra>_B4_NIR.tif

Hvert bånd er et enkelt GeoTIFF (uint8, EPSG:25832), klippet til litraens polygon.
Pixels uden for polygonen er 0 og sat som "nodata", så de er gennemsigtige i QGIS.
Rigtige pixels med værdien 0 sættes til 1, så de ikke forveksles med nodata.
En litra, der går over flere 1 km-fliser, sættes sammen automatisk.

Kombinationer (RGB, NDVI osv.) laves ikke her.

Allerede lavede litra springes over. Slet filerne for at lave dem igen.

Kør med ▷ i VS Code, eller fra projektmappen:  python -m src.pipeline.s06_orto
"""

import sys
from pathlib import Path

# Gør det muligt også at køre filen direkte (▷ i VS Code), ikke kun med python -m
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import math
import re
import time
from contextlib import ExitStack

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from rasterio.features import geometry_mask
from rasterio.merge import merge

from src import paths, stier

PIXEL = 0.125               # m
ORTO = re.compile(r"_1km_(\d+)_(\d+)\.tif$", re.IGNORECASE)


def orto_fliser():
    out = {}
    for p in paths.ORTO_DIR.glob("*.tif"):
        m = ORTO.search(p.name)
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = p
    return out


def fliser_for(geom):
    """De 1 km-fliser (N, E i km), som polygonen faktisk overlapper (ikke kun dens bbox)."""
    x0, y0, x1, y1 = geom.bounds
    return {(n, e) for n in range(int(y0 // 1000), int(y1 // 1000) + 1)
            for e in range(int(x0 // 1000), int(x1 // 1000) + 1)
            if geom.intersects(shapely.box(e * 1000, n * 1000, e * 1000 + 1000, n * 1000 + 1000))}


def klip(row, fliser):
    """Returnér (data [4,h,w] uint8, transform) eller None, hvis ortofoto mangler."""
    behov = fliser_for(row.geometry)
    if not behov <= fliser.keys():
        return None
    x0, y0, x1, y1 = row.geometry.bounds
    x0, y0 = math.floor(x0 / PIXEL) * PIXEL, math.floor(y0 / PIXEL) * PIXEL
    x1, y1 = math.ceil(x1 / PIXEL) * PIXEL, math.ceil(y1 / PIXEL) * PIXEL
    with ExitStack() as stack:
        srcs = [stack.enter_context(rasterio.open(fliser[t])) for t in sorted(behov)]
        data, transform = merge(srcs, bounds=(x0, y0, x1, y1), res=PIXEL, indexes=[1, 2, 3, 4], nodata=0)
    data = np.where(data == 0, 1, data).astype(np.uint8)           # 0 er reserveret til nodata
    uden_for = geometry_mask([row.geometry], out_shape=data.shape[1:], transform=transform)
    data[:, uden_for] = 0
    return data, transform


def gem(row, data, transform, crs):
    profil = {"driver": "GTiff", "dtype": "uint8", "count": 1, "crs": crs,
              "width": data.shape[2], "height": data.shape[1], "transform": transform,
              "nodata": 0, "compress": "deflate"}
    if data.shape[1] >= 256 and data.shape[2] >= 256:
        profil.update(tiled=True, blockxsize=256, blockysize=256)
    for b in range(1, 5):
        ud = stier.orto(row, b)
        ud.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(ud, "w", **profil) as dst:
            dst.write(data[b - 1], 1)
            dst.set_band_description(1, stier.BAAND_FILER[b])


def main():
    t0 = time.time()
    bev = gpd.read_file(paths.BEVOKSNINGER_V, layer="bevoksninger")
    fliser = orto_fliser()
    done = bev.apply(lambda r: all(stier.orto(r, b).exists() for b in range(1, 5)), axis=1)
    todo = bev[~done]
    print(f"Litra: {len(bev)}  færdige: {int(done.sum())}  skal laves: {len(todo)}")

    mangler = []
    for i, r in enumerate(todo.itertuples(), 1):
        res = klip(r, fliser)
        if res is None:
            mangler.append(r.bevoksning_id)
        else:
            gem(r, *res, bev.crs)
        if i % 100 == 0 or i == len(todo):
            print(f"  [{i}/{len(todo)}] {time.time() - t0:.0f}s")

    if mangler:
        print(f"Advarsel: {len(mangler)} litra mangler ortofoto og er sprunget over, "
              f"fx {mangler[:3]}")
    print(f"Gemt: {paths.ORTO_LITRA}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
