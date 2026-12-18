"""Project paths and fixed settings, in one place.

Paths are built from this file's location, so they work no matter which
folder a script or the app is started from.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
ASSETS = ROOT / "app" / "assets"
FIGURES = ROOT / "reports" / "figures"

RAW_CSV = DATA_RAW / "diabetic_data.csv"
IDS_MAPPING_CSV = DATA_RAW / "IDS_mapping.csv"
CLEAN_CSV = DATA_PROCESSED / "diabetic_clean.csv"
THRESHOLD_JSON = MODELS / "threshold.json"

SEED = 42
TARGET = "readmit_30"
ID_COLUMNS = ("encounter_id", "patient_nbr")
