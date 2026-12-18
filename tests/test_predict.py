import pytest
from pydantic import ValidationError

from conftest import patient_dict
from readmission.predict import load, predict


def test_risk_is_a_probability_and_flag_follows_threshold(sample_patients):
    _, meta = load()
    for _, row in sample_patients.iterrows():
        out = predict(patient_dict(row))
        assert 0.0 <= out["risk"] <= 1.0
        assert out["flagged"] == (out["risk"] >= meta["threshold"])
        assert out["threshold"] == meta["threshold"]
        assert len(out["reasons"]) == 3
        assert out["model_version"] == meta["model_version"]


def test_samples_cover_flagged_and_missed_older_patients(sample_patients):
    assert len(sample_patients) == 25
    outs = [predict(patient_dict(r)) for _, r in sample_patients.iterrows()]
    assert any(o["flagged"] for o in outs) and not all(o["flagged"] for o in outs)
    older = sample_patients["age"].isin(["[70-80)", "[80-90)", "[90-100)"])
    missed = [
        not o["flagged"] and r["readmitted_30d"] == 1 and old
        for o, (_, r), old in zip(outs, sample_patients.iterrows(), older, strict=True)
    ]
    assert sum(missed) >= 3


def test_unknown_category_is_rejected_with_a_clear_message(sample_patients):
    p = patient_dict(sample_patients.iloc[0])
    p["discharge_disposition"] = "Moon base"
    with pytest.raises(ValidationError, match="discharge_disposition='Moon base' is not a known"):
        predict(p)


def test_out_of_range_and_extra_fields_are_rejected(sample_patients):
    p = patient_dict(sample_patients.iloc[0])
    with pytest.raises(ValidationError):
        predict({**p, "number_inpatient": -1})
    with pytest.raises(ValidationError):
        predict({**p, "age": "[100-110)"})
    with pytest.raises(ValidationError):
        predict({**p, "patient_nbr": "123"})


def test_reasons_are_the_largest_shap_effects(sample_patients):
    out = predict(patient_dict(sample_patients.iloc[0]))
    sizes = [abs(r["shap"]) for r in out["reasons"]]
    assert sizes == sorted(sizes, reverse=True)
    assert all(r["text"].startswith(r["label"]) for r in out["reasons"])
