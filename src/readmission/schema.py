"""PatientInput: one patient's features, checked against the values seen in training."""

from __future__ import annotations

import json
import re
from functools import lru_cache

from pydantic import BaseModel, ConfigDict, Field, model_validator

from readmission import config

AGE_BANDS = [f"[{a}-{a + 10})" for a in range(0, 100, 10)]
DRUG_FIELDS = [
    "metformin", "repaglinide", "glimepiride", "glipizide", "glyburide",
    "pioglitazone", "rosiglitazone", "insulin",
]  # fmt: skip


@lru_cache(maxsize=1)
def allowed_categories() -> dict[str, list[str]]:
    meta = json.loads((config.MODELS / "metadata.json").read_text())
    return meta["categories"]


class PatientInput(BaseModel):
    """Field names match the cleaned data's columns."""

    model_config = ConfigDict(extra="forbid")

    age: str = Field(description="Age band, e.g. [70-80)")
    race: str
    gender: str
    admission_type: str
    discharge_disposition: str
    admission_source: str
    medical_specialty: str
    time_in_hospital: int = Field(ge=1, le=14, description="Days in hospital")
    num_lab_procedures: int = Field(ge=0, le=200)
    num_procedures: int = Field(ge=0, le=20)
    num_medications: int = Field(ge=0, le=100)
    number_outpatient: int = Field(ge=0, le=100, description="Outpatient visits in the prior year")
    number_emergency: int = Field(ge=0, le=100, description="Emergency visits in the prior year")
    number_inpatient: int = Field(ge=0, le=50, description="Inpatient stays in the prior year")
    number_diagnoses: int = Field(ge=1, le=20)
    diag_1: str
    diag_2: str
    diag_3: str
    max_glu_serum: str
    A1Cresult: str
    metformin: str
    repaglinide: str
    glimepiride: str
    glipizide: str
    glyburide: str
    pioglitazone: str
    rosiglitazone: str
    insulin: str
    change: int = Field(ge=0, le=1, description="1 if diabetes medication was changed")
    diabetesMed: int = Field(ge=0, le=1, description="1 if any diabetes medication was prescribed")

    @model_validator(mode="after")
    def _known_values(self) -> PatientInput:
        if self.age not in AGE_BANDS:
            raise ValueError(f"age must be one of {AGE_BANDS}, got {self.age!r}")
        problems = []
        for col, allowed in allowed_categories().items():
            value = getattr(self, col)
            if value not in allowed:
                problems.append(f"{col}={value!r} is not a known value (allowed: {allowed})")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    @property
    def age_num(self) -> int:
        return int(re.match(r"\[(\d+)-", self.age).group(1)) + 5

    def to_row(self) -> dict:
        row = self.model_dump()
        row["age_num"] = self.age_num
        return row
