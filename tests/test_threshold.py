"""Cost rule unit tests, plus the plan's acceptance checks on the committed outputs."""

import json

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT
from readmission.fairness import fairness_table, wilson
from readmission.threshold import Costs, best_threshold, evaluate

ASSETS = ROOT / "app" / "assets"


def test_break_even():
    assert Costs().break_even == pytest.approx(500 / (0.18 * 15_000))


def test_evaluate_counts_and_savings():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.1, 0.5, 0.05, 0.3])
    r = evaluate(y, p, 0.3, Costs(readmit=10_000, followup=100, effect=0.5))
    assert (r["TP"], r["FP"], r["FN"], r["TN"]) == (1, 2, 1, 1)
    assert r["savings_per_1000"] == pytest.approx(1000 * (1 * 0.5 * 10_000 - 3 * 100) / 5)


def test_flag_is_at_or_above_threshold():
    r = evaluate(np.array([1, 0]), np.array([0.18, 0.1799]), 0.18)
    assert r["TP"] == 1 and r["FP"] == 0


def test_wilson_contains_point():
    lo, hi = wilson(30, 100)
    assert lo < 0.3 < hi


# --- acceptance checks (docs: plan "Project 1") on the committed model and extracts ---


def test_metrics_match_readme():
    meta = json.loads((ROOT / "models" / "metadata.json").read_text())
    m = meta["test_metrics"]
    assert m["roc_auc"] == pytest.approx(0.678, abs=0.001)
    assert m["pr_auc"] == pytest.approx(0.237, abs=0.001)
    assert meta["threshold"] == pytest.approx(0.18)


def test_default_costs_pick_018_and_save_about_23700():
    oof = pd.read_csv(ASSETS / "oof_predictions.csv")
    test = pd.read_csv(ASSETS / "test_predictions.csv")
    t = best_threshold(oof["y"], oof["risk"])
    assert t == pytest.approx(0.18)
    assert evaluate(test["y"], test["risk"], t)["savings_per_1000"] == pytest.approx(
        23_700, abs=200
    )


def test_recall_70_plus_is_24_4_percent():
    fair = fairness_table(pd.read_csv(ASSETS / "test_predictions.csv"), 0.18)
    row = fair[(fair["attribute"] == "age_group") & (fair["group"] == "70+")].iloc[0]
    assert row["recall"] == pytest.approx(0.244, abs=0.0005)
