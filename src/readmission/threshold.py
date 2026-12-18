"""Cost-based threshold (notebook 04).

Net savings = TP x EFFECT x C_READMIT - (TP + FP) x C_FOLLOWUP, against "no programme" = $0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Costs:
    readmit: float = 15_000  # cost of one readmission (assumption, HCUP order of magnitude)
    followup: float = 500  # cost of one follow-up (assumption)
    effect: float = 0.18  # share of readmissions a follow-up prevents (pooled RR 0.82)

    @property
    def break_even(self) -> float:
        """Risk above which a follow-up pays for itself on average."""
        return self.followup / (self.effect * self.readmit)


DEFAULT_COSTS = Costs()
THRESHOLD_GRID = np.round(np.arange(0.02, 0.601, 0.01), 2)


def evaluate(y_true, p, threshold: float, costs: Costs = DEFAULT_COSTS) -> dict:
    y_true = np.asarray(y_true)
    p = np.asarray(p)
    flag = p >= threshold
    tp = int((flag & (y_true == 1)).sum())
    fp = int((flag & (y_true == 0)).sum())
    fn = int((~flag & (y_true == 1)).sum())
    tn = int((~flag & (y_true == 0)).sum())
    savings = tp * costs.effect * costs.readmit - (tp + fp) * costs.followup
    return {
        "threshold": float(threshold),
        "flagged_pct": float(flag.mean()),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "savings_per_1000": 1000 * savings / len(y_true),
    }


def sweep(y_true, p, costs: Costs = DEFAULT_COSTS, grid=THRESHOLD_GRID) -> pd.DataFrame:
    return pd.DataFrame([evaluate(y_true, p, t, costs) for t in grid])


def best_threshold(y_true, p, costs: Costs = DEFAULT_COSTS, grid=THRESHOLD_GRID) -> float:
    """Threshold with the highest savings, chosen on out-of-fold TRAIN predictions."""
    s = sweep(y_true, p, costs, grid)
    return float(s.loc[s["savings_per_1000"].idxmax(), "threshold"])
