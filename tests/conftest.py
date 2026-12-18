import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
sys.path.insert(0, str(ROOT / "app"))


@pytest.fixture(scope="session")
def raw_sample() -> pd.DataFrame:
    from readmission.data import read_raw

    return read_raw(FIXTURES / "raw_sample.csv")


@pytest.fixture(scope="session")
def mappings() -> dict:
    from readmission.data import read_id_mappings

    return read_id_mappings(FIXTURES / "IDS_mapping.csv")


@pytest.fixture(scope="session")
def sample_patients() -> pd.DataFrame:
    return pd.read_csv(ROOT / "app" / "assets" / "sample_patients.csv")


def patient_dict(row: pd.Series) -> dict:
    drop = {"sample", "readmitted_30d", "age_num"}
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items() if k not in drop}
