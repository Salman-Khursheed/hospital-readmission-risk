"""Patient-grouped split and the two models of notebook 03."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from readmission.config import SEED


def grouped_split(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    """First fold of a 5-fold StratifiedGroupKFold is the test set (about 20%).
    A patient is never in both train and test."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(sgkf.split(X, y, groups))
    overlap = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
    assert not overlap, "a patient appears in both train and test"
    return train_idx, test_idx


def cv_splitter() -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


def make_logreg(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("pre", make_preprocessor(num_cols, cat_cols)),
            ("model", LogisticRegression(max_iter=2000)),
        ]
    )


def make_hgb(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("pre", make_preprocessor(num_cols, cat_cols)),
            (
                "model",
                HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500, random_state=SEED),
            ),
        ]
    )
