"""Find de ortofotos i orto_foraar/, som overlapper polygonerne i omraade_polygoner/.

Polygonerne læses fra alle .json- og .geojson-filer i omraade_polygoner/
(gpkg-filen bruges ikke). Punkter og linjer i filerne ignoreres.

Filnavnene har formen <år>_1km_<N>_<E>.tif, hvor N og E er koordinaterne
(i km, EPSG:25832) for det sydvestlige hjørne af et felt på 1 x 1 km. Derfor kan
feltets udstrækning findes uden at åbne de store tif-filer.

Resultatet gemmes i orto_polygon_overlap.csv med én række pr. kombination af
fil og område. omraade er navnet på polygonfilen, fx "Ryde plantage".

Bagefter flyttes de valgte filer til 02data/raw/orto. Filer, der allerede findes
dér, springes over og bliver liggende i orto_foraar/. Listen dannes ud fra både
orto_foraar/ og 02data/raw/orto, så allerede flyttede filer bliver stående på
listen, når scriptet køres igen.
"""

import re
import shutil
import warnings
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

BASE = Path(__file__).resolve().parent
ORTO_DIR = BASE / "orto_foraar"
TARGET_DIR = BASE.parent / "02data" / "raw" / "orto"
POLYGON_DIR = BASE / "omraade_polygoner"
OUTPUT_FILE = BASE / "orto_polygon_overlap.csv"

CRS = "EPSG:25832"
TILE_SIZE = 1000  # meter
TILE_NAME = re.compile(r"\d+_1km_(\d+)_(\d+)\.tif$", re.IGNORECASE)


def load_polygons(polygon_dir):
    """Returnér alle polygoner fra .json/.geojson-filerne med en omraade-kolonne."""
    paths = sorted(polygon_dir.glob("*.json")) + sorted(polygon_dir.glob("*.geojson"))
    if not paths:
        raise FileNotFoundError(f"Ingen .json/.geojson-filer fundet i {polygon_dir}")

    frames = []
    for path in paths:
        with warnings.catch_warnings():
            # Nogle filer har kolonner, der ligner JSON uden at være det.
            warnings.simplefilter("ignore", UserWarning)
            gdf = gpd.read_file(path)
        gdf = gdf.to_crs(CRS)
        gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])]
        frame = gpd.GeoDataFrame(geometry=gdf.geometry.make_valid(), crs=CRS)
        frame["omraade"] = path.stem
        frames.append(frame)

    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=CRS)


def load_tiles(orto_dirs):
    """Returnér en GeoDataFrame med ét 1 km-felt for hver tif-fil i mapperne."""
    rows = []
    for orto_dir in orto_dirs:
        for path in sorted(orto_dir.glob("*.tif")):
            match = TILE_NAME.match(path.name)
            if match is None:
                raise ValueError(f"Uventet filnavn: {path.name}")
            north = int(match.group(1)) * 1000
            east = int(match.group(2)) * 1000
            rows.append(
                {
                    "fil": path.name,
                    "geometry": box(east, north, east + TILE_SIZE, north + TILE_SIZE),
                }
            )

    if not rows:
        raise FileNotFoundError(f"Ingen tif-filer fundet i {orto_dirs}")
    tiles = gpd.GeoDataFrame(rows, geometry="geometry", crs=CRS)
    return tiles.drop_duplicates("fil").reset_index(drop=True)


def find_overlaps(tiles, polygons):
    """Returnér én række pr. (fil, omraade), hvor de to overlapper."""
    joined = gpd.sjoin(tiles, polygons, predicate="intersects")
    overlaps = joined[["fil", "omraade"]].drop_duplicates()
    return overlaps.sort_values(["omraade", "fil"]).reset_index(drop=True)


def move_files(names, source_dir, target_dir):
    """Flyt filerne. Filer, der allerede findes i target_dir, bliver liggende.

    Returnér antal flyttede og antal oversprungne filer.
    """
    paths = [source_dir / name for name in names]
    paths = [path for path in paths if path.exists()]
    skipped = [path for path in paths if (target_dir / path.name).exists()]

    target_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        target = target_dir / path.name
        if not target.exists():
            shutil.move(path, target)
    return len(paths) - len(skipped), len(skipped)


def main():
    polygons = load_polygons(POLYGON_DIR)
    tiles = load_tiles([ORTO_DIR, TARGET_DIR])

    overlaps = find_overlaps(tiles, polygons)
    overlaps.to_csv(OUTPUT_FILE, index=False)

    for omraade, files in overlaps.groupby("omraade")["fil"]:
        print(f"{omraade}: {len(files)} filer")
        for name in files:
            print(f"  {name}")

    print()
    print(f"Filer i alt: {len(tiles)}")
    print(f"Filer der overlapper mindst ét område: {overlaps['fil'].nunique()}")
    print(f"Områder med mindst én fil: {overlaps['omraade'].nunique()} af {polygons['omraade'].nunique()}")
    print(f"Gemt i: {OUTPUT_FILE}")

    moved, skipped = move_files(overlaps["fil"].unique(), ORTO_DIR, TARGET_DIR)
    print(f"Flyttet til {TARGET_DIR}: {moved} filer")
    print(f"Sprunget over (findes allerede i målmappen): {skipped} filer")


if __name__ == "__main__":
    main()
