"""Model inputs: the X / y split of notebook 03."""

from __future__ import annotations

import pandas as pd

DROP = ["encounter_id", "patient_nbr", "readmit_30", "age"]


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return features, target and patient groups. `age` (the band) is kept out of X;
    `age_num` (its midpoint) is the model's age feature."""
    y = df["readmit_30"]
    groups = df["patient_nbr"]
    X = df.drop(columns=[c for c in DROP + ["set"] if c in df.columns])
    return X, y, groups


def column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    num_cols = X.select_dtypes("number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    return num_cols, cat_cols
