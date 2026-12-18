"""Pick 25 test-set patients for the app: spread across risk and age bands, with at least
3 patients aged 70+ who were readmitted but whom the model did not flag."""

from __future__ import annotations

import numpy as np
import pandas as pd

from readmission.config import SEED
from readmission.fairness import AGE_GROUP
from readmission.features import DROP

N_SAMPLES = 25
N_MISSED_70 = 3
RISK_BANDS = [0.0, 0.08, 0.18, 0.30, 1.01]


def pick_samples(test: pd.DataFrame, risk: np.ndarray, threshold: float) -> pd.DataFrame:
    t = test.assign(risk=risk, age_group=test["age"].map(AGE_GROUP))
    t["band"] = pd.cut(t["risk"], RISK_BANDS, right=False, labels=False)

    missed = t[(t["age_group"] == "70+") & (t["readmit_30"] == 1) & (t["risk"] < threshold)]
    chosen = missed.sample(N_MISSED_70, random_state=SEED)

    rest = t.drop(index=chosen.index)
    per_cell = rest.groupby(["band", "age_group"], observed=True, group_keys=False).apply(
        lambda g: g.sample(min(len(g), 2), random_state=SEED)
    )
    need = N_SAMPLES - len(chosen)
    extra = per_cell.sample(need, random_state=SEED) if len(per_cell) > need else per_cell
    out = pd.concat([chosen, extra]).sort_values("risk", ascending=False)

    extra = ["risk", "band", "age_group", "set"]
    out = out.drop(columns=[c for c in DROP if c != "age"] + [c for c in extra if c in out])
    out.insert(0, "sample", [f"Sample {i:02d}" for i in range(1, len(out) + 1)])
    out["readmitted_30d"] = test.loc[out.index, "readmit_30"].to_numpy()
    return out.reset_index(drop=True)
