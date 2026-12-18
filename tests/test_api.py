import sys

import pytest
from fastapi.testclient import TestClient

from conftest import ROOT, patient_dict

sys.path.insert(0, str(ROOT))
from api.main import app  # noqa: E402

from readmission.predict import predict  # noqa: E402

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


@pytest.mark.parametrize("i", range(5))
def test_api_matches_predict(sample_patients, i):
    p = patient_dict(sample_patients.iloc[i])
    r = client.post("/predict", json=p)
    assert r.status_code == 200
    assert r.json()["risk"] == pytest.approx(predict(p)["risk"], abs=1e-12)


def test_api_rejects_unknown_category(sample_patients):
    p = patient_dict(sample_patients.iloc[0]) | {"race": "Martian"}
    r = client.post("/predict", json=p)
    assert r.status_code == 422
    assert "race='Martian' is not a known value" in r.text
