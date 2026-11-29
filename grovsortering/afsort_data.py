"""Flyt de filer i 02data/raw, som IKKE overlapper polygonerne, til for_meget/.

Det omvendte af sorting_data.py og sorting_ortofotos.py. Polygonerne læses på
samme måde som i sorting_ortofotos.py, men fra alle .json/.geojson-filer i
02data/processed/.

Alle undermapper i 02data/raw gennemgås. Kun fliser med navne som
PUNKTSKY_1km_<N>_<E>.laz eller <år>_1km_<N>_<E>.tif behandles; N og E er
koordinaterne (i km, EPSG:25832) for det sydvestlige hjørne af et felt på
1 x 1 km. Andre filer (fx Aarhus_skov/Aarhus_skov.geojson) bliver liggende.

En flise flyttes sammen med sine hjælpefiler, dvs. filer i samme mappe hvis navn
starter med flisens navn uden endelse efterfulgt af et punktum (.md5, .lazx,
.tif.aux.xml osv.). Filerne lægges i for_meget/<undermappe>/, fx
for_meget/lidar/. Filer, der allerede findes dér, springes over.

Listen over fliser uden for polygonerne gemmes i afsort_liste.csv. Den dannes
ud fra både 02data/raw og for_meget/, så allerede flyttede filer bliver stående
på listen, når scriptet køres igen.
"""

import re
import shutil
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

from sorting_ortofotos import CRS, load_polygons

BASE = Path(__file__).resolve().parent
RAW_DIR = BASE.parent / "02data" / "raw"
POLYGON_DIR = BASE.parent / "02data" / "processed"
TARGET_DIR = BASE / "for_meget"
OUTPUT_FILE = BASE / "afsort_liste.csv"

TILE_SIZE = 1000  # meter
TILE_NAME = re.compile(r"_1km_(\d+)_(\d+)\.(?:laz|tif)$", re.IGNORECASE)


def load_tiles(root_dirs):
    """Returnér én række pr. flise i undermapperne af root_dirs."""
    rows = []
    for root_dir in root_dirs:
        if not root_dir.exists():
            continue
        for folder in sorted(p for p in root_dir.iterdir() if p.is_dir()):
            for path in sorted(folder.iterdir()):
                match = TILE_NAME.search(path.name)
                if not path.is_file() or match is None:
                    continue
                north = int(match.group(1)) * 1000
                east = int(match.group(2)) * 1000
                rows.append(
                    {
                        "mappe": folder.name,
                        "fil": path.name,
                        "geometry": box(east, north, east + TILE_SIZE, north + TILE_SIZE),
                    }
                )

    tiles = gpd.GeoDataFrame(rows, columns=["mappe", "fil", "geometry"], geometry="geometry", crs=CRS)
    return tiles.drop_duplicates(["mappe", "fil"]).reset_index(drop=True)


def find_outside(tiles, polygons):
    """Returnér de fliser, der ikke overlapper nogen polygon."""
    inside = tiles.intersects(polygons.union_all())
    outside = tiles.loc[~inside, ["mappe", "fil"]]
    return outside.sort_values(["mappe", "fil"]).reset_index(drop=True)


def with_sidecars(path):
    """Returnér flisen og dens hjælpefiler i samme mappe."""
    prefix = path.name[: -len(path.suffix)] + "."
    return [p for p in sorted(path.parent.iterdir()) if p.is_file() and p.name.startswith(prefix)]


def move_files(outside, source_root, target_root):
    """Flyt fliserne og deres hjælpefiler. Filer, der allerede findes, bliver liggende.

    Returnér antal flyttede og antal oversprungne fliser.
    """
    moved = skipped = 0
    for row in outside.itertuples():
        path = source_root / row.mappe / row.fil
        if not path.exists():
            continue
        target_dir = target_root / row.mappe
        if (target_dir / path.name).exists():
            skipped += 1
        else:
            moved += 1

        target_dir.mkdir(parents=True, exist_ok=True)
        for file in with_sidecars(path):
            target = target_dir / file.name
            if not target.exists():
                shutil.move(file, target)
    return moved, skipped


def main():
    polygons = load_polygons(POLYGON_DIR)
    tiles = load_tiles([RAW_DIR, TARGET_DIR])

    outside = find_outside(tiles, polygons)
    outside.to_csv(OUTPUT_FILE, index=False)

    for mappe, files in outside.groupby("mappe")["fil"]:
        total = (tiles["mappe"] == mappe).sum()
        print(f"{mappe}: {len(files)} af {total} filer uden for polygonerne")
        for name in files:
            print(f"  {name}")

    print()
    print(f"Gemt i: {OUTPUT_FILE}")

    moved, skipped = move_files(outside, RAW_DIR, TARGET_DIR)
    print(f"Flyttet til {TARGET_DIR}: {moved} filer (plus hjælpefiler)")
    print(f"Sprunget over (findes allerede i målmappen): {skipped} filer")


if __name__ == "__main__":
    main()
