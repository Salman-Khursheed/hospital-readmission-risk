"""SHAP reasons for one patient, summed back from one-hot columns to the original fields."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

LABELS = {
    "age_num": "Age",
    "race": "Race",
    "gender": "Gender",
    "admission_type": "Admission type",
    "discharge_disposition": "Discharged to",
    "admission_source": "Admitted from",
    "medical_specialty": "Admitting specialty",
    "time_in_hospital": "Days in hospital",
    "num_lab_procedures": "Lab procedures",
    "num_procedures": "Other procedures",
    "num_medications": "Medications",
    "number_outpatient": "Outpatient visits, prior year",
    "number_emergency": "Emergency visits, prior year",
    "number_inpatient": "Inpatient stays, prior year",
    "number_diagnoses": "Number of diagnoses",
    "diag_1": "Main diagnosis",
    "diag_2": "Second diagnosis",
    "diag_3": "Third diagnosis",
    "max_glu_serum": "Glucose serum test",
    "A1Cresult": "A1C test",
    "change": "Diabetes medication changed",
    "diabetesMed": "On diabetes medication",
    "insulin": "Insulin",
    "metformin": "Metformin",
    "repaglinide": "Repaglinide",
    "glimepiride": "Glimepiride",
    "glipizide": "Glipizide",
    "glyburide": "Glyburide",
    "pioglitazone": "Pioglitazone",
    "rosiglitazone": "Rosiglitazone",
}


class Explainer:
    def __init__(self, model: Pipeline):
        self.pre = model.named_steps["pre"]
        self.booster = model.named_steps["model"]
        num_cols = list(self.pre.transformers_[0][2])
        cat_cols = list(self.pre.transformers_[1][2])
        ohe = self.pre.named_transformers_["cat"]
        # the original column behind each one-hot model column
        self.orig_of = np.array(
            num_cols + [c for c, cats in zip(cat_cols, ohe.categories_, strict=True) for _ in cats]
        )
        self.columns = num_cols + cat_cols
        self.tree = shap.TreeExplainer(self.booster)

    def contributions(self, X: pd.DataFrame) -> tuple[float, pd.DataFrame]:
        """Base value (log-odds) and one row per original field: value, SHAP log-odds."""
        sv = self.tree(self.pre.transform(X))
        values = sv.values[0]
        base = float(np.ravel(sv.base_values)[0])
        per_col = pd.Series(values).groupby(self.orig_of).sum()
        out = pd.DataFrame(
            {
                "feature": per_col.index,
                "label": [LABELS.get(c, c) for c in per_col.index],
                "value": [X.iloc[0][c] for c in per_col.index],
                "shap": per_col.to_numpy(),
            }
        )
        out = out.reindex(out["shap"].abs().sort_values(ascending=False).index)
        return base, out.reset_index(drop=True)


@lru_cache(maxsize=2)
def _explainer_for(model_id: int, model: Pipeline) -> Explainer:
    return Explainer(model)


def get_explainer(model: Pipeline) -> Explainer:
    return _explainer_for(id(model), model)


VALUE_LABELS = {
    "discharge_disposition": {
        "Discharged to home": "Home",
        "Discharged/transferred to SNF": "Skilled nursing facility",
        "Discharged/transferred to another rehab fac including rehab units of a hospital .": (
            "Rehab facility"
        ),
        "Discharged/transferred to another short term hospital": "Another short-term hospital",
        "Discharged/transferred to another type of inpatient care institution": (
            "Another inpatient care institution"
        ),
        "Discharged/transferred to home with home health service": "Home, with home health care",
    },
    "medical_specialty": {
        "Emergency/Trauma": "Emergency and trauma",
        "Family/GeneralPractice": "Family or general practice",
        "InternalMedicine": "Internal medicine",
        "Orthopedics-Reconstructive": "Orthopedics, reconstructive",
        "Surgery-General": "General surgery",
    },
    "race": {"AfricanAmerican": "African American"},
    "max_glu_serum": {"NotTested": "Not tested", "Norm": "Normal"},
    "A1Cresult": {"NotTested": "Not tested", "Norm": "Normal"},
}
DRUG_VALUES = {"No": "not prescribed", "Steady": "steady dose", "Up": "dose raised",
               "Down": "dose lowered"}  # fmt: skip
DRUGS = {"insulin", "metformin", "repaglinide", "glimepiride", "glipizide", "glyburide",
         "pioglitazone", "rosiglitazone"}  # fmt: skip


def pretty(feature: str, value) -> str:
    """A readable version of one field's value, for the form and the reasons."""
    if feature == "age_num":
        lo = int(value) - 5
        return f"{lo}-{lo + 9}"
    if feature in {"change", "diabetesMed"}:
        return "yes" if int(value) == 1 else "no"
    if feature in DRUGS:
        return DRUG_VALUES.get(value, value)
    return VALUE_LABELS.get(feature, {}).get(value, str(value))


def describe(row) -> str:
    direction = "raises" if row["shap"] > 0 else "lowers"
    return f"{row['label']}: {pretty(row['feature'], row['value'])} ({direction} risk)"
