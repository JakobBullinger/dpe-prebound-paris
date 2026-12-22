"""Smoke tests for the Streamlit app (app/streamlit_app.py): every view renders without an exception.

Run from the repository root:  python -m pytest tests/
Needs data/processed/app_buildings.parquet (committed; rebuilt by `python -m src.report.app_data`).
"""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
KEY = "75115|311|RUE DE VAUGIRARD"  # the README screenshot building


def run(**query) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    for k, v in query.items():
        at.query_params[k] = v
    return at.run()


def ok(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_data_present_and_consistent():
    b = pd.read_parquet(ROOT / "data" / "processed" / "app_buildings.parquet")
    assert b.key.is_unique and len(b) > 10_000
    assert b.peer_ratio_pct.between(0, 1).all()
    assert (b.realisation_lo <= b.realisation).all() and (b.realisation <= b.realisation_hi).all()
    assert KEY in set(b.key)


def test_start_page():
    at = run()
    ok(at)
    assert len(at.button) >= 3  # example buildings


def test_building_view_and_wording():
    at = run(b=KEY)
    ok(at)
    assert [m.value for m in at.metric][:1] == ["43 m²"]
    text = " ".join(m.value for m in at.markdown)
    assert "buildings like this one" in text  # P1: the heating estimate is for buildings like this, not this one


def test_example_button_opens_building():
    at = run()
    at.button(key="ex_G").click().run()
    ok(at)
    assert at.query_params.get("b")


def test_similar_and_back_buttons():
    at = run(b=KEY)
    [x for x in at.button if x.label.startswith("Compare with")][0].click().run()
    ok(at)
    assert at.session_state["mode"] == "Building type"
    assert at.session_state["g_lab"] == "E"
    at.sidebar.segmented_control[0].set_value("Address").run()
    ok(at)


def test_back_button():
    at = run(b=KEY)
    [x for x in at.button if x.label.startswith("Back to")][0].click().run()
    ok(at)
    assert "b" not in at.query_params


@pytest.mark.parametrize("label,period", [("D", "before 1948"), ("G", "2006 and later")])
def test_group_view(label, period):
    at = run()
    at.sidebar.segmented_control[0].set_value("Building type").run()
    at.sidebar.selectbox(key="g_lab").set_value(label).run()
    at.sidebar.selectbox(key="g_per").set_value(period).run()
    ok(at)
    if period == "2006 and later":  # too few buildings: falls back to a wider group, with a warning
        assert any("Fewer than" in w.value for w in at.warning)


def test_about_page():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.switch_page("about.py").run()
    ok(at)
    assert any("About the study" in t.value for t in at.title)
    assert len(at.metric) == 3


def test_share_above_one_phrased_as_multiple():
    """Buildings with very low predicted heating: '1.9 times', never 'an estimated 187% ... happens'."""
    at = run(b="75120|43|RUE PIXERECOURT")
    ok(at)
    text = " ".join(m.value for m in at.markdown)
    assert "times</b>" in text and "187%" not in text


def test_paris_labels_flat_in_every_single_year_out_set():
    """Paris headline: the weather response stays level across labels C-G whichever single year is left out
    (post-hoc check, src/france/paris_year_check.py). Only the level moves with the years."""
    import json
    res = json.loads((ROOT / "results" / "results.json").read_text())
    if "paris_year_check" not in res:
        pytest.skip("paris_year_check is not part of run_all (README, Reproduce)")
    rows = res["paris_year_check"]["rows"]
    single = {k: v for k, v in rows.items() if k.startswith("without 20") and " and " not in k}
    assert len(single) == 8
    for k, v in single.items():
        assert v["slope_ci_lo"] <= 0 <= v["slope_ci_hi"], k
