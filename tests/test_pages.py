"""Headless tests of the Streamlit pages, run on the committed model, sample and corpus."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import app_data
import config as cfg

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest

needed = [cfg.MODELS_DIR / "best_model.joblib", cfg.CHUNKS_PATH, ROOT / "data" / "processed" / "test_sample.csv"]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in needed), reason="model, sample or corpus not in this checkout")


def page(name):
    """A page script with the sidebar choices that app.py normally sets."""
    import streamlit as st
    st.cache_resource.clear()
    st.cache_data.clear()
    sample = pd.read_csv(ROOT / "data" / "processed" / "test_sample.csv", parse_dates=["time"])
    row = sample.iloc[-1]
    at = AppTest.from_file(str(ROOT / "app_pages" / f"{name}.py"), default_timeout=180)
    at.session_state["site"] = row["site"]
    at.session_state["view"] = dict(time=row["time"].strftime("%Y-%m-%d %H:%M"), source=app_data.TEST)
    return at.run()


def texts(at):
    return " ".join([e.value for e in at.markdown] + [e.value for e in at.info] + [e.value for e in at.warning] + [e.value for e in at.caption])


def test_guidance_answers_a_topical_question_with_numbered_sources():
    at = page("guidance")
    assert not at.exception, [e.value for e in at.exception]
    at.text_input(key="query").set_value("When should crew transfers to turbines stop because of wave height?").run()
    assert not at.exception, [e.value for e in at.exception]
    body = texts(at)
    assert "No guidance on this was found" not in body and "[1]" in body
    assert any(h.value == "Sources" for h in at.subheader)


def test_guidance_says_nothing_found_for_an_off_topic_question():
    at = page("guidance")
    at.text_input(key="query").set_value("What is the best pizza topping?").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("No guidance on this was found" in e.value for e in at.info)


def test_guidance_filters_can_remove_every_document():
    at = page("guidance")
    at.multiselect(key="kinds").set_value([]).run()
    at.text_input(key="query").set_value("crane lifting wind").run()
    assert not at.exception, [e.value for e in at.exception]


def test_dense_search_is_hidden_without_the_embedding_library(monkeypatch):
    monkeypatch.setattr(app_data.importlib.util, "find_spec", lambda name: None)
    assert app_data.dense_available() is False
    at = page("guidance")
    assert not at.exception, [e.value for e in at.exception]


def test_data_page_shows_the_summary():
    at = page("data")
    assert not at.exception, [e.value for e in at.exception]
    assert any(m.label == "Hourly rows" for m in at.metric)


def test_performance_page_shows_forecast_input_results():
    at = page("performance")
    assert not at.exception, [e.value for e in at.exception]
    assert any("Forecast-model inputs" in h.value for h in at.subheader)


def test_about_page_states_the_measured_shift():
    at = page("about")
    assert not at.exception, [e.value for e in at.exception]
    assert "archived" in " ".join(m.value for m in at.markdown)
