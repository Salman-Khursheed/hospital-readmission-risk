"""The stable interface the app and the API use.

    predict(patient) -> {risk, flagged, threshold, reasons, model_version}

V2 models replace the files in models/ only; this signature stays.
"""

from __future__ import annotations

import json
from functools import lru_cache

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from readmission import config, explain
from readmission.schema import PatientInput


@lru_cache(maxsize=1)
def load() -> tuple[Pipeline, dict]:
    meta = json.loads((config.MODELS / "metadata.json").read_text())
    model = joblib.load(config.MODELS / meta["model_file"])
    return model, meta


def to_frame(patient: PatientInput) -> pd.DataFrame:
    _, meta = load()
    cols = meta["features"]["numeric"] + meta["features"]["categorical"]
    row = patient.to_row()
    return pd.DataFrame([{c: row[c] for c in cols}])


def predict(patient: PatientInput | dict, n_reasons: int = 3) -> dict:
    """Score one patient. Raises pydantic.ValidationError on unknown or out-of-range values."""
    if not isinstance(patient, PatientInput):
        patient = PatientInput.model_validate(patient)
    model, meta = load()
    X = to_frame(patient)
    risk = float(model.predict_proba(X)[0, 1])
    _, contrib = explain.get_explainer(model).contributions(X)
    top = contrib.head(n_reasons)
    return {
        "risk": risk,
        "flagged": risk >= meta["threshold"],
        "threshold": float(meta["threshold"]),
        "reasons": [
            {
                "feature": r.feature,
                "label": r.label,
                "value": r.value.item() if hasattr(r.value, "item") else r.value,
                "shap": float(r.shap),
                "text": explain.describe(r._asdict()),
            }
            for r in top.itertuples(index=False)
        ],
        "model_version": meta["model_version"],
    }
