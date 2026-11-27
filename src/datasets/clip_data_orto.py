"""Clip ortofotos i 02data/raw/orto til polygonerne i 02data/processed.

Polygonerne læses fra alle .json- og .geojson-filer i 02data/processed og lægges
sammen til ét arbejdsområde. Punkter og linjer ignoreres, og ugyldige polygoner
rettes.

Hver ortofoto beskæres til den del af arbejdsområdet, der ligger inden for
flisen, og pixels uden for polygonerne sættes til 0 (nodata). Resultatet gemmes
under samme filnavn i 02data/clippet_polygon. Pixels inden for polygonerne er
uændrede, fordi der gemmes tabsfrit (DEFLATE) i stedet for JPEG.

Fliser uden overlap springes over, og det samme gør fliser, der allerede er
clippet. Slet en fil i clippet_polygon/ for at lave den igen.

Kør fra projektmappen:  python src/datasets/clip_data_orto.py
"""

import warnings
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
from rasterio.mask import mask
from shapely.geometry import MultiPolygon, box

ROOT = Path(__file__).resolve().parents[2]
POLYGON_DIR = ROOT / "02data" / "processed"
ORTO_DIR = ROOT / "02data" / "raw" / "orto"
OUTPUT_DIR = ROOT / "02data" / "clippet_polygon"

CRS = "EPSG:25832"
NODATA = 0


def polygonal(geom):
    """Returnér kun de polygonale dele af en geometri (kan være tom)."""
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    parts = getattr(geom, "geoms", [])
    polygons = [p for part in parts for p in getattr(polygonal(part), "geoms", [polygonal(part)])]
    return MultiPolygon([p for p in polygons if p.geom_type == "Polygon" and not p.is_empty])


def load_area(polygon_dir):
    """Returnér foreningen af alle polygoner i .json/.geojson-filerne."""
    paths = sorted(polygon_dir.glob("*.json")) + sorted(polygon_dir.glob("*.geojson"))
    if not paths:
        raise FileNotFoundError(f"Ingen .json/.geojson-filer fundet i {polygon_dir}")

    frames = []
    for path in paths:
        with warnings.catch_warnings():
            # Nogle filer har kolonner, der ligner JSON uden at være det.
            warnings.simplefilter("ignore", UserWarning)
            gdf = gpd.read_file(path)
        geoms = gdf.to_crs(CRS).geometry
        geoms = geoms[geoms.geom_type.isin(["Polygon", "MultiPolygon"])]
        frames.append(geoms.make_valid().apply(polygonal))

    return polygonal(gpd.GeoSeries(pd.concat(frames), crs=CRS).union_all())


def clip_tile(src_path, area, out_path):
    """Clip én flise til området. Returnér False, hvis flisen ikke overlapper."""
    with rasterio.open(src_path) as src:
        part = polygonal(area.intersection(box(*src.bounds)))
        if part.is_empty or part.area == 0:
            return False

        data, transform = mask(src, [part], crop=True, nodata=NODATA)
        profile = src.profile.copy()
        profile.update(
            height=data.shape[1],
            width=data.shape[2],
            transform=transform,
            nodata=NODATA,
            compress="deflate",
            predictor=2,
            tiled=True,
            blockxsize=512,
            blockysize=512,
            BIGTIFF="IF_SAFER",
            # Ellers gemmer GDAL det 4. bånd som alpha (gennemsigtighed).
            ALPHA="UNSPECIFIED",
        )
        profile.pop("photometric", None)

        # Skriv til en midlertidig fil, så en afbrudt kørsel ikke efterlader
        # en halv fil, som næste kørsel ville springe over.
        tmp_path = out_path.with_name(out_path.stem + ".tmp.tif")
        with rasterio.open(tmp_path, "w", **profile) as dst:
            dst.write(data)
            dst.colorinterp = src.colorinterp
        tmp_path.replace(out_path)
    return True


def clip_all(orto_dir=ORTO_DIR, polygon_dir=POLYGON_DIR, output_dir=OUTPUT_DIR, limit=None):
    area = load_area(polygon_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(orto_dir.glob("*.tif"))[:limit]

    clipped = skipped = no_overlap = 0
    for i, path in enumerate(paths, start=1):
        out_path = output_dir / path.name
        if out_path.exists():
            status = "findes allerede"
            skipped += 1
        elif clip_tile(path, area, out_path):
            status = "clippet"
            clipped += 1
        else:
            status = "intet overlap"
            no_overlap += 1
        print(f"[{i}/{len(paths)}] {path.name}: {status}")

    print()
    print(f"Clippet: {clipped}")
    print(f"Sprunget over (findes allerede): {skipped}")
    print(f"Intet overlap med polygonerne: {no_overlap}")
    print(f"Gemt i: {output_dir}")


if __name__ == "__main__":
    clip_all()
