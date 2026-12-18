"""Recall and false positive rate by group (notebook 05)."""

from __future__ import annotations

import numpy as np
import pandas as pd

AGE_GROUP = {
    "[0-10)": "<50", "[10-20)": "<50", "[20-30)": "<50", "[30-40)": "<50", "[40-50)": "<50",
    "[50-60)": "50-69", "[60-70)": "50-69",
    "[70-80)": "70+", "[80-90)": "70+", "[90-100)": "70+",
}  # fmt: skip
AGE_ORDER = ["<50", "50-69", "70+"]
SMALL_GROUP = 100  # fewer readmitted patients than this: too small to judge


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval for a proportion k / n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return (centre - half, centre + half)


def group_metrics(data: pd.DataFrame, by: str) -> pd.DataFrame:
    """`data` needs columns y (0/1), flag (bool) and the group column `by`."""
    rows = []
    for g, d in data.groupby(by, observed=True):
        pos, neg = d[d["y"] == 1], d[d["y"] == 0]
        tp, fp = int(pos["flag"].sum()), int(neg["flag"].sum())
        lo, hi = wilson(tp, len(pos))
        rows.append(
            {
                "attribute": by,
                "group": g,
                "n": len(d),
                "readmitted": len(pos),
                "base_rate": d["y"].mean(),
                "flagged_pct": d["flag"].mean(),
                "recall": tp / len(pos) if len(pos) else np.nan,
                "recall_lo": lo,
                "recall_hi": hi,
                "fpr": fp / len(neg) if len(neg) else np.nan,
                "small_group": len(pos) < SMALL_GROUP,
            }
        )
    return pd.DataFrame(rows)


def fairness_table(preds: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """`preds` needs risk, y, race, gender and age_group columns."""
    fair = preds.assign(
        flag=preds["risk"] >= threshold,
        age_group=pd.Categorical(preds["age_group"], categories=AGE_ORDER, ordered=True),
    )
    return pd.concat(
        [group_metrics(fair, a) for a in ["age_group", "race", "gender"]], ignore_index=True
    )
