"""Find de LiDAR-filer i lidar/, som overlapper polygonerne i 02data/processed/.

Polygonerne læses fra alle .json/.geojson-filer i 02data/processed/ (Holstebro
og Aarhus) på samme måde som i sorting_ortofotos.py.

Filnavnene har formen PUNKTSKY_1km_<N>_<E>.laz, hvor N og E er koordinaterne
(i km, EPSG:25832) for det sydvestlige hjørne af et felt på 1 x 1 km. Derfor kan
feltets udstrækning findes uden at åbne de store LAZ-filer.

Resultatet gemmes i lidar_polygon_overlap.csv med én række pr. kombination af
fil og område. omraade er navnet på polygonfilen, fx "Ryde plantage".

Bagefter flyttes de valgte filer (og deres .md5-filer) til 02data/raw/lidar.
Filer, der allerede findes dér, springes over og bliver liggende i lidar/.
Listen dannes ud fra både lidar/ og 02data/raw/lidar, så allerede flyttede filer
bliver stående på listen, når scriptet køres igen.
"""

import re
import shutil
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

from sorting_ortofotos import load_polygons

BASE = Path(__file__).resolve().parent
LIDAR_DIR = BASE / "lidar"
TARGET_DIR = BASE.parent / "02data" / "raw" / "lidar"
POLYGON_DIR = BASE.parent / "02data" / "processed"
OUTPUT_FILE = BASE / "lidar_polygon_overlap.csv"

TILE_SIZE = 1000  # meter
TILE_NAME = re.compile(r"PUNKTSKY_1km_(\d+)_(\d+)\.laz$", re.IGNORECASE)


def load_tiles(lidar_dirs, crs):
    """Returnér en GeoDataFrame med ét 1 km-felt for hver LAZ-fil i mapperne."""
    rows = []
    for lidar_dir in lidar_dirs:
        for path in sorted(lidar_dir.glob("*.laz")):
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
        raise FileNotFoundError(f"Ingen LAZ-filer fundet i {lidar_dirs}")
    tiles = gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)
    return tiles.drop_duplicates("fil").reset_index(drop=True)


def find_overlaps(tiles, polygons):
    """Returnér én række pr. (fil, omraade), hvor de to overlapper."""
    joined = gpd.sjoin(tiles, polygons, predicate="intersects")
    overlaps = joined[["fil", "omraade"]].drop_duplicates()
    return overlaps.sort_values(["omraade", "fil"]).reset_index(drop=True)


def move_files(names, source_dir, target_dir):
    """Flyt LAZ-filerne og deres .md5-filer.

    Filer, der allerede findes i target_dir, bliver liggende i source_dir.
    Returnér antal flyttede og antal oversprungne LAZ-filer.
    """
    laz_paths = [source_dir / name for name in names]
    laz_paths = [path for path in laz_paths if path.exists()]
    md5_paths = [path.with_suffix(".md5") for path in laz_paths]
    md5_paths = [path for path in md5_paths if path.exists()]
    skipped = [path for path in laz_paths if (target_dir / path.name).exists()]

    target_dir.mkdir(parents=True, exist_ok=True)
    for path in laz_paths + md5_paths:
        target = target_dir / path.name
        if not target.exists():
            shutil.move(path, target)
    return len(laz_paths) - len(skipped), len(skipped)


def main():
    polygons = load_polygons(POLYGON_DIR)
    tiles = load_tiles([LIDAR_DIR, TARGET_DIR], polygons.crs)

    overlaps = find_overlaps(tiles, polygons)
    overlaps.to_csv(OUTPUT_FILE, index=False)

    for omraade, files in overlaps.groupby("omraade")["fil"]:
        print(f"{omraade}: {len(files)} filer")
        for name in files:
            print(f"  {name}")

    print()
    print(f"Filer i alt: {len(tiles)}")
    print(f"Filer der overlapper mindst én polygon: {overlaps['fil'].nunique()}")
    print(f"Områder med mindst én fil: {overlaps['omraade'].nunique()} af {polygons['omraade'].nunique()}")
    print(f"Gemt i: {OUTPUT_FILE}")

    moved, skipped = move_files(overlaps["fil"].unique(), LIDAR_DIR, TARGET_DIR)
    print(f"Flyttet til {TARGET_DIR}: {moved} LAZ-filer")
    print(f"Sprunget over (findes allerede i målmappen): {skipped} LAZ-filer")


if __name__ == "__main__":
    main()
