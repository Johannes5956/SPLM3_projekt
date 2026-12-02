"""Alle stier i projektet samlet ét sted.

Scripts importerer stierne herfra i stedet for at skrive dem selv. Flyttes en
mappe, er det kun her, der skal rettes.

Regel for dataflow:
    02data/raw/        input, som vi har hentet (LiDAR, ortofoto). Ændres aldrig af kode.
    02data/processed/  input-polygoner + Holstebros bevoksningsliste (Excel).
                       Ændres aldrig af kode.
    02data/interim/    mellemresultater fra pipeline-scripts. Kan slettes og laves igen.
    02data/dataset/    det færdige datasæt, som modellerne læser:
                         labels.gpkg   én række pr. litra: labels, split og stier til filerne
                         punktskyer/<kommune>/<plantage>/<litra>.npz (+ _baand.npz)
                         orto/<kommune>/<plantage>/<litra>_B1_R.tif ... _B4_NIR.tif
    03outputs/         modeller, resultater og figurer.

Stierne til den enkelte litras filer laves af src/stier.py.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CONFIGS = ROOT / "01configs"
OMRAADER = CONFIGS / "omraader.yaml"             # alle områder: med / udeluk
BAAND_KOMB = CONFIGS / "baandkombinationer.csv"  # bånd og indeks (formler)
SPLITS = CONFIGS / "splits.yaml"                 # train/val/test pr. område (s04)
AUGMENTATION = CONFIGS / "augmentation.yaml"     # indstillinger for augmentering (s08)
MODELLER = CONFIGS / "modeller"                  # én yaml pr. model (fx pointnext_s.yaml)
DATA = ROOT / "02data"
OUTPUTS = ROOT / "03outputs"

# ---- input (læses kun) ----
RAW = DATA / "raw"
LIDAR_DIR = RAW / "lidar"
ORTO_DIR = RAW / "orto"
POLYGON_DIR = DATA / "processed"           # Holstebro-filer + Aarhus_skov.geojson
AARHUS_FILE = POLYGON_DIR / "Aarhus_skov.geojson"
HOLSTEBRO_EXCEL = POLYGON_DIR / "Bevoksningsliste_samlet.xlsx"   # appens bevoksningsliste
ORTO_CLIP_DIR = DATA / "clippet_polygon"

# ---- mellemresultater (laves af src/pipeline) ----
INTERIM = DATA / "interim"
BEVOKSNINGER = INTERIM / "bevoksninger.gpkg"          # s01: én række pr. litra
BEVOKSNING_ARTER = INTERIM / "bevoksning_arter.csv"   # s01: én række pr. art i en litra
BEVOKSNINGER_V = INTERIM / "bevoksninger_vedmasse.gpkg"  # s02: s01 + vedmasse
PUNKTSKY_STATUS = INTERIM / "punktskyer_status.csv"   # s03: antal punkter og status pr. litra
SPLIT_TABEL = INTERIM / "splits.csv"                  # s04: split pr. litra
SPLIT_OMRAADER = INTERIM / "split_omraader.gpkg"      # s04: split-områderne på kort (QGIS)

# ---- færdigt datasæt (det modellerne læser) ----
DATASET = DATA / "dataset"
LABELS = DATASET / "labels.gpkg"                      # s07: én række pr. litra med alt
PUNKTSKYER = DATASET / "punktskyer"                   # s03 (+ s05's _baand.npz)
ORTO_LITRA = DATASET / "orto"                         # s06: bånd klippet pr. litra
VALGT_VINDUE = PUNKTSKYER / "valgt_vindue.json"       # s05: vindue til bånd pr. punkt
AUGMENT_PLAN = DATASET / "augment_plan.csv"           # s08: de 8 varianter pr. train-litra

# ---- output ----
RESULTS = OUTPUTS / "results"
PREDICTIONS = OUTPUTS / "predictions"
LOGS = OUTPUTS / "logs"
FIGURES = OUTPUTS / "figures"
