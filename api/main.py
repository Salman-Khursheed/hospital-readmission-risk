"""FastAPI service around predict(): POST /predict, GET /health.

Run: uvicorn api.main:app --reload   (from the repo root, with src/ installed or on PYTHONPATH)
"""

from __future__ import annotations

from fastapi import FastAPI

from readmission.predict import load, predict
from readmission.schema import PatientInput

app = FastAPI(title="Readmission risk", version="1.0.0")


@app.get("/health")
def health() -> dict:
    _, meta = load()
    return {"status": "ok", "model_version": meta["model_version"]}


@app.post("/predict")
def predict_endpoint(patient: PatientInput) -> dict:
    return predict(patient)
