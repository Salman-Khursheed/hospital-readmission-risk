"""Shared pieces for the app pages: data loaders, theme, chart settings, formatting."""

from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
ROOT = APP.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from readmission import config  # noqa: E402
from readmission.threshold import Costs  # noqa: E402

# Almanac tokens as hex, for Altair (Vega cannot read oklch). Source values in style.css.
INK = "#060e15"
INK_2 = "#182027"
MUTED = "#3b434b"
RULE = "#a1a9af"
SHEET = "#e5eaef"
ACCENT = "#970d63"
NEUTRAL_MARK = "#7b838a"  # "lowers risk" bars; checked against ACCENT for colour-blind separation
BASE_RATE_LABEL = "Base rate"


def setup(title: str) -> None:
    """Call first on every page."""
    css = (APP / "style.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")
    st.title(title)


@st.cache_resource
def model_and_meta():
    from readmission.predict import load

    return load()


@st.cache_data
def metadata() -> dict:
    return json.loads((config.MODELS / "metadata.json").read_text())


@st.cache_data
def samples() -> pd.DataFrame:
    return pd.read_csv(config.ASSETS / "sample_patients.csv")


@st.cache_data
def test_predictions() -> pd.DataFrame:
    return pd.read_csv(config.ASSETS / "test_predictions.csv")


@st.cache_data
def oof_predictions() -> pd.DataFrame:
    return pd.read_csv(config.ASSETS / "oof_predictions.csv")


def current_costs() -> Costs:
    return st.session_state.get("costs", Costs())


def current_threshold() -> float:
    return float(st.session_state.get("threshold", metadata()["threshold"]))


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def money(x: float) -> str:
    sign = "-" if x < 0 else ""
    return f"{sign}${abs(x):,.0f}"


def ledger(rows: list[dict], columns: list[tuple[str, str, bool]], point=None, small=None) -> str:
    """A printed table. columns: (key, heading, is_number). `point`/`small`: row predicates."""
    head = "".join(
        f'<th class="num">{escape(h)}</th>' if num else f"<th>{escape(h)}</th>"
        for _, h, num in columns
    )
    body = []
    for r in rows:
        cls = "point" if point and point(r) else "small" if small and small(r) else ""
        cells = "".join(
            f'<td class="num">{escape(str(r[k]))}</td>' if num else f"<td>{escape(str(r[k]))}</td>"
            for k, _, num in columns
        )
        body.append(f'<tr class="{cls}">{cells}</tr>')
    rows_html = "".join(body)
    return f'<table class="ledger"><thead><tr>{head}</tr></thead><tbody>{rows_html}</tbody></table>'


def chart_title(text: str, subtitle: str) -> alt.TitleParams:
    return alt.TitleParams(
        text,
        subtitle=subtitle,
        anchor="start",
        font="Hanken Grotesk",
        fontSize=17,
        fontWeight=600,
        color=INK,
        subtitleFont="Newsreader",
        subtitleFontSize=14,
        subtitleColor=MUTED,
        offset=14,
    )


def chart_config(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(background=SHEET, font="IBM Plex Mono")
        .configure_view(stroke=None)
        .configure_axis(
            labelFont="IBM Plex Mono",
            labelColor=MUTED,
            titleFont="Newsreader",
            titleFontWeight=500,
            titleColor=MUTED,
            titleFontSize=13,
            gridColor=RULE,
            gridOpacity=0.5,
            domainColor=MUTED,
            tickColor=MUTED,
        )
        .configure_legend(labelFont="Newsreader", titleFont="Newsreader", labelColor=INK_2)
    )
