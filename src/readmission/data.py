"""Download, load and clean the UCI data (the logic of notebook 02, unchanged)."""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from readmission import config

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"

ID_COLS = [
    "encounter_id",
    "patient_nbr",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
]

UNKNOWN_LABELS = {"NULL", "Not Mapped", "Not Available", "Unknown/Invalid"}

DRUGS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
    "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "examide", "citoglipton", "insulin",
    "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
]  # fmt: skip


def download_raw(dest: Path = config.DATA_RAW, url: str = UCI_ZIP_URL) -> Path:
    """Download the UCI zip and unpack the two CSVs, unless they are already there."""
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "diabetic_data.csv"
    if target.exists() and (dest / "IDS_mapping.csv").exists():
        return target
    with urllib.request.urlopen(url, timeout=120) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for member in zf.namelist():
            name = Path(member).name
            if name in {"diabetic_data.csv", "IDS_mapping.csv"}:
                (dest / name).write_bytes(zf.read(member))
    return target


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_raw(path: Path = config.RAW_CSV) -> pd.DataFrame:
    """Read the raw CSV. Only "?" is missing; "None" stays a real value ("test not done")."""
    return pd.read_csv(
        path,
        na_values=["?"],
        keep_default_na=False,
        # diagnosis codes are text ("250.83", "V57"); forcing str only matters for small files
        dtype={c: str for c in ID_COLS + ["diag_1", "diag_2", "diag_3"]},
        low_memory=False,
    )


def read_id_mappings(path: Path = config.IDS_MAPPING_CSV) -> dict[str, dict[str, str]]:
    """IDS_mapping.csv is three small tables stacked with blank lines in between."""
    raw_map = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    mappings: dict[str, dict[str, str]] = {}
    current = None
    for code_value, description in raw_map.itertuples(index=False):
        if code_value.endswith("_id"):
            current = code_value
            mappings[current] = {}
        elif code_value != "":
            mappings[current][code_value] = description.strip()
    return mappings


def end_of_life_codes(mappings: dict[str, dict[str, str]]) -> list[str]:
    """Discharge codes for death or hospice: these patients cannot be readmitted normally."""
    dd_map = mappings["discharge_disposition_id"]
    return [c for c, d in dd_map.items() if "expired" in d.lower() or "hospice" in d.lower()]


def group_rare(s: pd.Series, min_share: float = 0.01, other: str = "Other") -> pd.Series:
    share = s.value_counts(normalize=True)
    keep = share[share >= min_share].index
    return s.where(s.isin(keep), other)


def icd9_group(code) -> str:
    """Map an ICD-9 code to one of 9 groups (Strack et al. 2014), or "Missing"."""
    if pd.isna(code):
        return "Missing"
    if code.startswith(("V", "E")):
        return "Other"
    if code.startswith("250"):
        return "Diabetes"
    n = float(code)
    if 390 <= n < 460 or int(n) == 785:
        return "Circulatory"
    if 460 <= n < 520 or int(n) == 786:
        return "Respiratory"
    if 520 <= n < 580 or int(n) == 787:
        return "Digestive"
    if 800 <= n < 1000:
        return "Injury"
    if 710 <= n < 740:
        return "Musculoskeletal"
    if 580 <= n < 630 or int(n) == 788:
        return "Genitourinary"
    if 140 <= n < 240:
        return "Neoplasms"
    return "Other"


def clean(df: pd.DataFrame, mappings: dict[str, dict[str, str]]) -> pd.DataFrame:
    """All cleaning steps of notebook 02, in the same order."""
    df = df[~df["discharge_disposition_id"].isin(end_of_life_codes(mappings))].copy()
    df = df[df["gender"] != "Unknown/Invalid"].copy()

    df["readmit_30"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns="readmitted")
    df = df.drop(columns=["weight", "payer_code"])

    df["race"] = df["race"].fillna("Unknown")
    df["medical_specialty"] = group_rare(df["medical_specialty"].fillna("Unknown"))

    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col] = df[col].map(icd9_group)

    for col in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
        label = df[col].map(mappings[col]).fillna("Unknown")
        label = label.where(~label.isin(UNKNOWN_LABELS), "Unknown")
        df[col.replace("_id", "")] = group_rare(label)
        df = df.drop(columns=col)

    for col in ["max_glu_serum", "A1Cresult"]:
        df[col] = df[col].replace("None", "NotTested")

    share_no = (df[DRUGS] == "No").mean()
    df = df.drop(columns=share_no[share_no >= 0.99].index.tolist())

    df["change"] = (df["change"] == "Ch").astype(int)
    df["diabetesMed"] = (df["diabetesMed"] == "Yes").astype(int)
    df["age_num"] = df["age"].str.extract(r"\[(\d+)-")[0].astype(int) + 5

    assert df.isna().sum().sum() == 0, "there are still missing values"
    assert df["encounter_id"].is_unique, "duplicate encounters"
    assert set(np.unique(df["readmit_30"])) <= {0, 1}
    return df


def read_clean(path: Path = config.CLEAN_CSV) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"encounter_id": str, "patient_nbr": str})
