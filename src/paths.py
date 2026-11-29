"""Alle stier i projektet samlet ét sted.

Scripts importerer stierne herfra i stedet for at skrive dem selv. Flyttes en
mappe, er det kun her, der skal rettes.

Regel for dataflow:
    02data/raw/        input, som vi har hentet (LiDAR, ortofoto). Ændres aldrig af kode.
    02data/processed/  input-polygoner med bevoksningsdata (Holstebro + Aarhus).
                       Ændres aldrig af kode.
    02data/clippet_polygon/  ortofotos klippet til polygonerne (clip_data_orto.py).
    02data/interim/    alt, som pipeline-scripts laver undervejs. Kan slettes og
                       laves igen ved at køre scripts.
    03outputs/         modeller, resultater og figurer.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CONFIGS = ROOT / "01configs"
OMRAADER = CONFIGS / "omraader.yaml"             # alle områder: med / udeluk
BAAND_KOMB = CONFIGS / "baandkombinationer.csv"  # bånd og indeks (formler)
DATA = ROOT / "02data"
OUTPUTS = ROOT / "03outputs"

# ---- input (læses kun) ----
RAW = DATA / "raw"
LIDAR_DIR = RAW / "lidar"
ORTO_DIR = RAW / "orto"
POLYGON_DIR = DATA / "processed"           # Holstebro-filer + Aarhus_skov.geojson
AARHUS_FILE = POLYGON_DIR / "Aarhus_skov.geojson"
ORTO_CLIP_DIR = DATA / "clippet_polygon"

# ---- mellemresultater (laves af src/pipeline) ----
INTERIM = DATA / "interim"
BEVOKSNINGER = INTERIM / "bevoksninger.gpkg"          # trin 1: én række pr. bevoksning
BEVOKSNING_ARTER = INTERIM / "bevoksning_arter.csv"   # trin 1: én række pr. art i bevoksning
BEVOKSNINGER_V = INTERIM / "bevoksninger_vedmasse.gpkg"  # trin 2: trin 1 + vedmasse for alle
PUNKTSKYER = INTERIM / "punktskyer"                       # trin 3: én .npz pr. bevoksning
PUNKTSKY_INDEX = PUNKTSKYER / "index.csv"                 # trin 3: oversigt over .npz-filerne
SPLITS = CONFIGS / "splits.yaml"                          # trin 4: train/val/test pr. område
SPLIT_TABEL = INTERIM / "splits.csv"                      # trin 4: split pr. bevoksning
SPLIT_OMRAADER = INTERIM / "split_omraader.gpkg"          # trin 4: områderne på kort (til QGIS)
BAAND_DIR = INTERIM / "baand"                             # trin 5: bånd pr. punkt (én .npz pr. bevoksning)
VALGT_VINDUE = BAAND_DIR / "valgt_vindue.json"            # trin 5: det vindue, der bruges videre

# ---- output ----
RESULTS = OUTPUTS / "results"
PREDICTIONS = OUTPUTS / "predictions"
LOGS = OUTPUTS / "logs"
