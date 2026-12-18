"""Each app page runs without an exception (streamlit.testing AppTest)."""

import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT

PAGES = sorted((ROOT / "app" / "pages").glob("*.py"))


@pytest.mark.parametrize("page", PAGES, ids=[p.stem for p in PAGES])
def test_page_runs(page):
    at = AppTest.from_file(str(page), default_timeout=60).run()
    assert not at.exception, at.exception


def test_score_page_shows_risk_and_reacts_to_an_edit():
    at = AppTest.from_file(str(ROOT / "app" / "pages" / "1_Score_a_patient.py"), default_timeout=60)
    at.run()
    first = at.session_state["score_state"]["Sample 01"]["risk"]
    at.number_input(key="number_inpatient_Sample_01").set_value(9).run()
    assert not at.exception
    state = at.session_state["score_state"]["Sample 01"]
    assert state["prev"] == pytest.approx(first) and state["risk"] != first


def test_threshold_page_defaults_to_018():
    at = AppTest.from_file(str(ROOT / "app" / "pages" / "2_Choose_the_threshold.py"))
    at.run(timeout=60)
    assert not at.exception
    assert at.session_state["threshold"] == pytest.approx(0.18)
