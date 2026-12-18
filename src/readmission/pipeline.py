"""One command rebuilds everything: `python -m readmission.pipeline all`.

download -> clean -> train -> threshold -> assets. Each step can also be run on its own.
"""

from __future__ import annotations

import json
import platform
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn
import typer
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import cross_val_predict

from readmission import config, data, fairness, features, threshold, train

app = typer.Typer(add_completion=False, help=__doc__)

MODEL_FILES = {"Logistic regression": "logreg.joblib", "Gradient boosting": "hgb.joblib"}
SPLIT_CSV = config.DATA_PROCESSED / "split.csv"
OOF_CSV = config.DATA_PROCESSED / "oof_predictions.csv"
METADATA_JSON = config.MODELS / "metadata.json"


def _load_split() -> tuple[pd.DataFrame, pd.Series]:
    df = data.read_clean()
    split = pd.read_csv(SPLIT_CSV, dtype={"encounter_id": str})
    df = df.merge(split, on="encounter_id", validate="one_to_one")
    return df, df["set"] == "train"


@app.command()
def download() -> None:
    """Download the UCI zip into data/raw (skipped if the files are there)."""
    path = data.download_raw()
    typer.echo(f"Raw data: {path} (sha256 {data.sha256(path)[:12]}...)")


@app.command()
def clean() -> None:
    """Clean the raw data into data/processed/diabetic_clean.csv."""
    df = data.clean(data.read_raw(), data.read_id_mappings())
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.CLEAN_CSV, index=False)
    typer.echo(
        f"Clean: {len(df):,} rows x {df.shape[1]} cols, {df['patient_nbr'].nunique():,} patients, "
        f"base rate {df['readmit_30'].mean():.2%}"
    )


@app.command("train")
def train_models() -> None:
    """Patient-grouped split, then fit logistic regression and gradient boosting."""
    df = data.read_clean()
    X, y, groups = features.split_xy(df)
    num_cols, cat_cols = features.column_types(X)
    train_idx, test_idx = train.grouped_split(X, y, groups)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    config.MODELS.mkdir(parents=True, exist_ok=True)
    for name, make in [
        ("Logistic regression", train.make_logreg),
        ("Gradient boosting", train.make_hgb),
    ]:
        model = make(num_cols, cat_cols).fit(X_train, y_train)
        p = model.predict_proba(X_test)[:, 1]
        joblib.dump(model, config.MODELS / MODEL_FILES[name], compress=3)
        typer.echo(
            f"{name}: TEST ROC-AUC {roc_auc_score(y_test, p):.4f}  "
            f"PR-AUC {average_precision_score(y_test, p):.4f}"
        )

    split = pd.DataFrame({"encounter_id": df["encounter_id"], "set": "train"})
    split.loc[split.index[test_idx], "set"] = "test"
    split.to_csv(SPLIT_CSV, index=False)
    typer.echo(f"Split: train {len(train_idx):,}  test {len(test_idx):,} rows")


@app.command("threshold")
def choose_threshold() -> None:
    """Out-of-fold train predictions -> best threshold per model -> pick the model with the
    higher test savings. Writes models/threshold.json and models/metadata.json."""
    df, is_train = _load_split()
    X, y, groups = features.split_xy(df)
    X_train, y_train, g_train = X[is_train], y[is_train], groups[is_train]
    X_test, y_test = X[~is_train], y[~is_train]

    final, oof = {}, {}
    for name, fname in MODEL_FILES.items():
        model = joblib.load(config.MODELS / fname)
        oof[name] = cross_val_predict(
            clone(model), X_train, y_train, groups=g_train, cv=train.cv_splitter(),
            method="predict_proba",
        )[:, 1]  # fmt: skip
        t = threshold.best_threshold(y_train, oof[name])
        final[name] = threshold.evaluate(y_test, model.predict_proba(X_test)[:, 1], t)
        typer.echo(
            f"{name}: threshold {t:.2f}  test savings ${final[name]['savings_per_1000']:,.0f} "
            f"per 1,000  recall {final[name]['recall']:.3f}"
        )

    gb, lr = "Gradient boosting", "Logistic regression"
    chosen = gb if final[gb]["savings_per_1000"] >= final[lr]["savings_per_1000"] else lr
    row = final[chosen]
    c = threshold.DEFAULT_COSTS
    decision = {
        "model": chosen,
        "model_file": MODEL_FILES[chosen],
        "threshold": row["threshold"],
        "assumptions": {"C_READMIT": c.readmit, "C_FOLLOWUP": c.followup, "EFFECT": c.effect},
        "test": {
            k: row[k] for k in ["flagged_pct", "recall", "precision", "fpr", "savings_per_1000"]
        },
    }
    (config.MODELS / "threshold.json").write_text(json.dumps(decision, indent=2))

    pd.DataFrame({"risk": oof[chosen].round(6), "y": y_train.to_numpy()}).to_csv(
        OOF_CSV, index=False
    )
    _write_metadata(df, is_train, chosen, decision)
    typer.echo(f"Chosen: {chosen} at {row['threshold']:.2f}")


def _write_metadata(df: pd.DataFrame, is_train: pd.Series, chosen: str, decision: dict) -> None:
    import shap

    model = joblib.load(config.MODELS / MODEL_FILES[chosen])
    X, y, _ = features.split_xy(df)
    p = model.predict_proba(X[~is_train])[:, 1]
    num_cols, cat_cols = features.column_types(X)
    ohe = model.named_steps["pre"].named_transformers_["cat"]
    meta = {
        "model_version": f"v1-{chosen.lower().replace(' ', '-')}",
        "model": chosen,
        "model_file": decision["model_file"],
        "threshold": decision["threshold"],
        "trained_on": date.today().isoformat(),
        "features": {"numeric": num_cols, "categorical": cat_cols},
        "categories": {
            c: [str(v) for v in cats] for c, cats in zip(cat_cols, ohe.categories_, strict=True)
        },
        "numeric_ranges": {c: [float(X[c].min()), float(X[c].max())] for c in num_cols},
        "test_metrics": {
            "roc_auc": float(roc_auc_score(y[~is_train], p)),
            "pr_auc": float(average_precision_score(y[~is_train], p)),
            "base_rate": float(y[~is_train].mean()),
            **decision["test"],
        },
        "race_ablation": _race_ablation(model, X, y, is_train),
        "rows": {"train": int(is_train.sum()), "test": int((~is_train).sum())},
        "raw_data_sha256": data.sha256(config.RAW_CSV) if config.RAW_CSV.exists() else None,
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
            "shap": shap.__version__,
        },
    }
    METADATA_JSON.write_text(json.dumps(meta, indent=2))


def _race_ablation(model, X: pd.DataFrame, y: pd.Series, is_train: pd.Series) -> dict:
    """Refit the chosen model without `race` (notebook 05) and compare test ROC-AUC."""
    num_cols, cat_cols = features.column_types(X)
    no_race = [c for c in cat_cols if c != "race"]
    refit = train.make_preprocessor(num_cols, no_race)
    from sklearn.pipeline import Pipeline

    m = Pipeline([("pre", refit), ("model", clone(model.named_steps["model"]))])
    Xn = X.drop(columns="race")
    m.fit(Xn[is_train], y[is_train])
    with_race = roc_auc_score(y[~is_train], model.predict_proba(X[~is_train])[:, 1])
    without = roc_auc_score(y[~is_train], m.predict_proba(Xn[~is_train])[:, 1])
    return {"roc_auc_with_race": float(with_race), "roc_auc_without_race": float(without)}


@app.command()
def assets() -> None:
    """Write the small committed extracts the app reads into app/assets/."""
    from readmission.samples import pick_samples

    df, is_train = _load_split()
    decision = json.loads((config.MODELS / "threshold.json").read_text())
    model = joblib.load(config.MODELS / decision["model_file"])
    X, y, _ = features.split_xy(df)
    test = df[~is_train].reset_index(drop=True)
    risk = model.predict_proba(X[~is_train])[:, 1]

    config.ASSETS.mkdir(parents=True, exist_ok=True)
    preds = pd.DataFrame(
        {
            "risk": risk.round(6),
            "y": test["readmit_30"].to_numpy(),
            "age": test["age"].to_numpy(),
            "age_group": test["age"].map(fairness.AGE_GROUP).to_numpy(),
            "race": test["race"].to_numpy(),
            "gender": test["gender"].to_numpy(),
        }
    )
    preds.to_csv(config.ASSETS / "test_predictions.csv", index=False)
    pd.read_csv(OOF_CSV).to_csv(config.ASSETS / "oof_predictions.csv", index=False)

    samples = pick_samples(test, risk, decision["threshold"])
    samples.to_csv(config.ASSETS / "sample_patients.csv", index=False)
    typer.echo(
        f"Assets: {len(preds):,} test predictions, {len(samples)} samples -> {config.ASSETS}"
    )


@app.command()
def report() -> None:
    """Print the numbers the README reports, from the saved files."""
    meta = json.loads(METADATA_JSON.read_text())
    m = meta["test_metrics"]
    preds = pd.read_csv(config.ASSETS / "test_predictions.csv")
    fair = fairness.fairness_table(preds, meta["threshold"])
    age70 = fair[(fair["attribute"] == "age_group") & (fair["group"] == "70+")].iloc[0]
    typer.echo(f"Model {meta['model']}  threshold {meta['threshold']:.2f}")
    typer.echo(
        f"TEST ROC-AUC {m['roc_auc']:.4f}  PR-AUC {m['pr_auc']:.4f}  base {m['base_rate']:.4f}"
    )
    typer.echo(
        f"At threshold: flagged {m['flagged_pct']:.4f} recall {m['recall']:.4f} "
        f"precision {m['precision']:.4f} fpr {m['fpr']:.4f} savings ${m['savings_per_1000']:,.2f}"
    )
    typer.echo(f"70+ recall {age70['recall']:.4f}")


@app.command("all")
def run_all() -> None:
    """download, clean, train, threshold, assets, report."""
    download()
    clean()
    train_models()
    choose_threshold()
    assets()
    report()


if __name__ == "__main__":
    app()
