import altair as alt
import pandas as pd
import streamlit as st
import ui

from readmission.threshold import THRESHOLD_GRID, Costs, best_threshold, evaluate, sweep

ui.setup("Choose the threshold")
st.markdown(
    "A follow-up call costs money and prevents some readmissions. Set the costs; the page picks "
    "the threshold that saves most on the training patients, then reports it on the "
    "19,868 test patients the model never saw."
)

d = Costs()
left, right = st.columns([4, 8], gap="large")
with left:
    readmit = st.slider("Cost of one readmission ($)", 5_000, 30_000, int(d.readmit), 500)
    followup = st.slider("Cost of one follow-up call ($)", 100, 2_000, int(d.followup), 50)
    effect = st.slider(
        "Share of readmissions a follow-up prevents", 0.05, 0.40, d.effect, 0.01, format="%.2f"
    )
    costs = Costs(readmit=readmit, followup=followup, effect=effect)

    oof = ui.oof_predictions()
    best = best_threshold(oof["y"], oof["risk"], costs)
    by_hand = st.toggle("Set the threshold by hand")
    t = (
        st.slider("Threshold", float(THRESHOLD_GRID[0]), float(THRESHOLD_GRID[-1]), best, 0.01)
        if by_hand
        else best
    )
    st.session_state["costs"] = costs
    st.session_state["threshold"] = t
    st.caption(
        "Defaults: $15,000 per readmission and $500 per call are assumptions; 18% is the "
        "pooled effect of peri-discharge interventions in a meta-analysis of 42 trials "
        "(Leppin et al., 2014)."
    )

preds = ui.test_predictions()
r = evaluate(preds["y"], preds["risk"], t, costs)

with right:
    rows = [
        {"m": "Break-even risk (cost of a call / expected saving)", "v": ui.pct(costs.break_even)},
        {"m": "Threshold used" + (" (set by hand)" if by_hand else " (best on training data)"),
         "v": f"{t:.2f}"},
        {"m": "Patients flagged for a call", "v": ui.pct(r["flagged_pct"])},
        {"m": "Readmissions caught (recall)", "v": ui.pct(r["recall"])},
        {"m": "Flagged patients readmitted (precision)", "v": ui.pct(r["precision"])},
        {"m": "Net savings per 1,000 discharges", "v": ui.money(r["savings_per_1000"])},
    ]  # fmt: skip
    st.html(
        '<div class="sheet"><h3>On the test patients</h3>'
        + ui.ledger(rows, [("m", "Measure", False), ("v", "Value", True)],
                    point=lambda row: row["m"].startswith("Net savings"))
        + "</div>"
    )  # fmt: skip

    curve = sweep(preds["y"], preds["risk"], costs)
    curve["savings"] = curve["savings_per_1000"]
    line = (
        alt.Chart(curve)
        .mark_line(color=ui.ACCENT, strokeWidth=2)
        .encode(
            x=alt.X("threshold:Q", title="Threshold", axis=alt.Axis(format=".2f")),
            y=alt.Y("savings:Q", title="Net savings per 1,000 discharges ($)",
                    axis=alt.Axis(format=",.0f")),
        )
    )  # fmt: skip
    hover = (
        alt.Chart(curve)
        .mark_point(size=60, opacity=0)
        .encode(
            x="threshold:Q",
            y="savings:Q",
            tooltip=[
                alt.Tooltip("threshold:Q", title="Threshold", format=".2f"),
                alt.Tooltip("savings:Q", title="Savings per 1,000 ($)", format=",.0f"),
                alt.Tooltip("recall:Q", title="Recall", format=".1%"),
                alt.Tooltip("flagged_pct:Q", title="Flagged", format=".1%"),
            ],
        )
    )
    zero = (
        alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=ui.MUTED, strokeWidth=1).encode(y="y:Q")
    )
    marker = (
        alt.Chart(pd.DataFrame({"x": [t]}))
        .mark_rule(color=ui.INK, strokeDash=[4, 3])
        .encode(x="x:Q")
    )
    here = pd.DataFrame(
        {"x": [t], "y": [r["savings_per_1000"]], "label": [ui.money(r["savings_per_1000"])]}
    )
    point = (
        alt.Chart(here)
        .mark_point(filled=True, size=70, color=ui.ACCENT, stroke=ui.SHEET, strokeWidth=2)
        .encode(x="x:Q", y="y:Q")
    )
    point_label = (
        alt.Chart(here)
        .mark_text(align="left", dx=8, dy=-10, font="IBM Plex Mono", fontSize=12, color=ui.INK_2)
        .encode(x="x:Q", y="y:Q", text="label:N")
    )
    st.altair_chart(
        ui.chart_config(
            (zero + line + marker + point + point_label + hover).properties(
                height=360,
                title=ui.chart_title(
                    "Savings at every threshold",
                    "Test patients. The dashed rule is the threshold in use.",
                ),
            )
        ),
        width="stretch",
    )
    if r["savings_per_1000"] <= 0:
        st.warning(
            "At these costs no threshold pays for itself: a follow-up programme would lose money."
        )
