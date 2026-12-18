import altair as alt
import streamlit as st
import ui

from readmission.explain import pretty
from readmission.fairness import AGE_ORDER, fairness_table

ui.setup("Fairness")
t = ui.current_threshold()
st.markdown(
    f"Does the model catch readmissions equally well across groups? Recall and false positive "
    f"rate on the test patients at threshold **{t:.2f}** (set on the threshold page)."
)

fair = fairness_table(ui.test_predictions(), t)
names = {"age_group": "Age", "race": "Race", "gender": "Gender"}

age = fair[fair["attribute"] == "age_group"].copy()
age["group"] = age["group"].astype(str)
age["label"] = age["recall"].map(lambda v: f"{100 * v:.1f}%")

dots = alt.Chart(age).encode(
    y=alt.Y("group:N", sort=AGE_ORDER, title="Age group",
            axis=alt.Axis(labelFont="IBM Plex Mono", labelColor=ui.INK_2)),
    x=alt.X("recall:Q", title="Recall: share of readmissions flagged (95% interval)",
            axis=alt.Axis(format=".0%"),
            scale=alt.Scale(domain=[0, max(0.5, age["recall_hi"].max())])),
    tooltip=[
        alt.Tooltip("group:N", title="Age group"),
        alt.Tooltip("recall:Q", title="Recall", format=".1%"),
        alt.Tooltip("recall_lo:Q", title="95% low", format=".1%"),
        alt.Tooltip("recall_hi:Q", title="95% high", format=".1%"),
        alt.Tooltip("readmitted:Q", title="Readmitted", format=","),
        alt.Tooltip("fpr:Q", title="False positive rate", format=".1%"),
    ],
)  # fmt: skip
chart = (
    dots.mark_rule(color=ui.ACCENT, strokeWidth=2).encode(x="recall_lo:Q", x2="recall_hi:Q")
    + dots.mark_point(filled=True, size=110, color=ui.ACCENT, stroke=ui.SHEET, strokeWidth=2)
    + dots.mark_text(dy=-14, font="IBM Plex Mono", fontSize=12, color=ui.INK_2)
    .encode(text="label:N")
)  # fmt: skip

chart = chart.properties(
    height=300,
    title=ui.chart_title(
        "Recall by age",
        "Patients 70 and over have the highest readmission rate, yet the model flags a "
        "smaller share of their readmissions.",
    ),
)
st.altair_chart(ui.chart_config(chart), width="stretch")

rows = []
for _, g in fair.iterrows():
    lo, hi = g["recall_lo"], g["recall_hi"]
    rows.append(
        {
            "attr": names[g["attribute"]],
            "group": pretty(g["attribute"], str(g["group"])),
            "n": f"{g['n']:,}",
            "readmitted": f"{g['readmitted']:,}",
            "base": ui.pct(g["base_rate"]),
            "recall": ui.pct(g["recall"]),
            "ci": f"{100 * lo:.1f}-{100 * hi:.1f}%",
            "fpr": ui.pct(g["fpr"]),
            "small": bool(g["small_group"]),
            "point": g["attribute"] == "age_group" and str(g["group"]) == "70+",
        }
    )
cols = [
    ("attr", "Attribute", False), ("group", "Group", False), ("n", "Patients", True),
    ("readmitted", "Readmitted", True), ("base", "Base rate", True), ("recall", "Recall", True),
    ("ci", "95% interval", True), ("fpr", "False positive rate", True),
]  # fmt: skip
abl = ui.metadata()["race_ablation"]
st.html(
    '<div class="sheet"><h3>All groups</h3>'
    + ui.ledger(rows, cols, point=lambda r: r["point"], small=lambda r: r["small"])
    + '<p class="label" style="margin-top:.6rem">Greyed rows have fewer than 100 readmitted '
    "patients: too few to judge. Refitting the model without race gives test ROC-AUC "
    f'<span class="num">{abl["roc_auc_without_race"]:.4f}</span> against '
    f'<span class="num">{abl["roc_auc_with_race"]:.4f}</span> with it, so the model does not '
    "rely on race directly.</p></div>"
)
