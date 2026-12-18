import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import ui
from pydantic import ValidationError

from readmission import explain
from readmission.predict import predict, to_frame
from readmission.schema import AGE_BANDS, DRUG_FIELDS, PatientInput

ui.setup("Score a patient")
st.markdown(
    "Risk that a diabetic patient is readmitted within 30 days of discharge, from a model "
    "trained on 130 US hospitals, 1999-2008. Pick a sample patient, then change any field."
)

meta = ui.metadata()
cats = meta["categories"]
samples = ui.samples()
base_rate = meta["test_metrics"]["base_rate"]
threshold = meta["threshold"]

left, right = st.columns([5, 7], gap="large")

with left:
    name = st.selectbox("Sample patient", samples["sample"], index=0)
    rec = samples.set_index("sample").loc[name]
    k = name.replace(" ", "_")

    def pick(field, label, options=None):
        options = options or cats[field]
        value = str(rec[field])
        return st.selectbox(
            label,
            options,
            index=options.index(value),
            key=f"{field}_{k}",
            format_func=lambda v: explain.pretty(field, v),
        )

    def count(field, label, lo, hi):
        return st.number_input(
            label, min_value=lo, max_value=hi, value=int(rec[field]), step=1, key=f"{field}_{k}"
        )

    values = {}
    with st.expander("Patient and stay", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            values["age"] = pick("age", "Age band", AGE_BANDS)
            values["gender"] = pick("gender", "Gender")
            values["race"] = pick("race", "Race")
            values["time_in_hospital"] = count("time_in_hospital", "Days in hospital", 1, 14)
        with c2:
            values["discharge_disposition"] = pick("discharge_disposition", "Discharged to")
            values["admission_type"] = pick("admission_type", "Admission type")
            values["admission_source"] = pick("admission_source", "Admitted from")
            values["medical_specialty"] = pick("medical_specialty", "Admitting specialty")
    with st.expander("Visits in the year before", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            values["number_inpatient"] = count("number_inpatient", "Inpatient stays", 0, 50)
        with c2:
            values["number_emergency"] = count("number_emergency", "Emergency visits", 0, 100)
        with c3:
            values["number_outpatient"] = count("number_outpatient", "Outpatient visits", 0, 100)
    with st.expander("Diagnoses and procedures"):
        c1, c2 = st.columns(2)
        with c1:
            values["diag_1"] = pick("diag_1", "Main diagnosis")
            values["diag_2"] = pick("diag_2", "Second diagnosis")
            values["diag_3"] = pick("diag_3", "Third diagnosis")
            values["number_diagnoses"] = count("number_diagnoses", "Number of diagnoses", 1, 20)
        with c2:
            values["num_lab_procedures"] = count("num_lab_procedures", "Lab procedures", 0, 200)
            values["num_procedures"] = count("num_procedures", "Other procedures", 0, 20)
            values["num_medications"] = count("num_medications", "Medications", 0, 100)
    with st.expander("Tests and diabetes drugs"):
        c1, c2 = st.columns(2)
        with c1:
            values["A1Cresult"] = pick("A1Cresult", "A1C test")
            values["max_glu_serum"] = pick("max_glu_serum", "Glucose serum test")
            values["change"] = int(
                st.toggle("Diabetes medication changed", bool(rec["change"]), key=f"change_{k}")
            )
            values["diabetesMed"] = int(
                st.toggle("On diabetes medication", bool(rec["diabetesMed"]), key=f"dm_{k}")
            )
        with c2:
            for drug in DRUG_FIELDS:
                values[drug] = pick(drug, drug.capitalize())

with right:
    try:
        patient = PatientInput(**values)
    except ValidationError as err:
        st.error(f"This patient cannot be scored: {err.errors()[0]['msg']}")
        st.stop()

    model, _ = ui.model_and_meta()
    result = predict(patient)
    risk = result["risk"]

    state = st.session_state.setdefault("score_state", {})
    last = state.get(name)
    if last is None:
        state[name] = {"risk": risk, "prev": None}
    elif abs(last["risk"] - risk) > 1e-12:
        state[name] = {"risk": risk, "prev": last["risk"]}
    prev = state[name]["prev"]

    flagged = result["flagged"]
    cls = "flagged" if flagged else ""
    change_line = ""
    if prev is not None:
        diff = 100 * (risk - prev)
        change_line = (
            f'<p class="note">Before your last change: <span class="num">{ui.pct(prev)}</span> '
            f'(<span class="num">{diff:+.1f}</span> points)</p>'
        )
    decision = (
        "Offer a follow-up call"
        if flagged
        else "No follow-up call at this threshold; usual discharge care"
    )
    outcome = "was" if int(rec["readmitted_30d"]) == 1 else "was not"
    st.html(
        f"""<div class="sheet">
<p class="label">30-day readmission risk</p>
<p class="figure {cls}">{ui.pct(risk)}</p>
<p class="note">Average patient: <span class="num">{ui.pct(base_rate)}</span>.
Follow-up threshold: <span class="num">{ui.pct(threshold, 0)}</span>.</p>
{change_line}
<p class="decision {cls}">{decision}</p>
</div>"""
    )

    reasons = "".join(f"<li>{r['text']}</li>" for r in result["reasons"])
    st.html(
        f"""<div class="sheet"><h3>Why this score</h3>
<p class="label">The three fields that move this patient's score most, from SHAP.</p>
<ol class="reasons">{reasons}</ol></div>"""
    )

    base, contrib = explain.get_explainer(model).contributions(to_frame(patient))
    top = contrib.head(6).copy()
    top["label"] = [
        f"{lab}: {explain.pretty(f, v)}"
        for lab, f, v in zip(top["label"], top["feature"], top["value"], strict=True)
    ]
    rest = contrib["shap"].iloc[6:].sum()
    steps = pd.concat(
        [top[["label", "shap"]], pd.DataFrame([{"label": "All other fields", "shap": rest}])],
        ignore_index=True,
    )
    steps["end"] = base + steps["shap"].cumsum()
    steps["start"] = steps["end"] - steps["shap"]
    steps["direction"] = np.where(steps["shap"] > 0, "Raises risk", "Lowers risk")
    steps["effect"] = steps["shap"].map(lambda v: f"{v:+.2f}")
    order = steps["label"].tolist()

    bars = (
        alt.Chart(steps)
        .mark_bar(height=14)
        .encode(
            y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelFont="Newsreader",
                    labelFontSize=13, labelColor=ui.INK_2, labelLimit=260,
                    labelOverlap=False)),
            x=alt.X("start:Q", title="Score (log-odds)"),
            x2="end:Q",
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                range=[ui.ACCENT, ui.NEUTRAL_MARK]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[alt.Tooltip("label:N", title="Field"),
                     alt.Tooltip("effect:N", title="Effect (log-odds)")],
        )
    )  # fmt: skip
    base_rule = (
        alt.Chart(pd.DataFrame({"x": [base]}))
        .mark_rule(color=ui.INK, strokeWidth=1)
        .encode(x="x:Q")
    )
    chart = (base_rule + bars).properties(
        height=7 * 34 + 140,  # rows plus title, legend and axis
        title=ui.chart_title(
            "Score, field by field",
            "From the average patient (left rule) to this one.",
        ),
    )
    st.altair_chart(ui.chart_config(chart), width="stretch")
    st.caption(
        f"{name} is a real test-set patient (identifiers removed). In the data this patient "
        f"{outcome} readmitted within 30 days. Model {result['model_version']}."
    )
