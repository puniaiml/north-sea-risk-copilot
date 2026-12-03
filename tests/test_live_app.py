"""End-to-end test of Live mode with a fake Open-Meteo, so the real model and feature code run offline."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as cfg
import live_data

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest

needed = [cfg.MODELS_DIR / "best_model.joblib", cfg.CHUNKS_PATH, ROOT / "data" / "processed" / "test_sample.csv"]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in needed), reason="model, sample or corpus not in this checkout")


class FakeResponse:
    status_code = 200

    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


def fake_get_factory(calls):
    """A requests.get that answers like Open-Meteo for a list of locations: one object per location."""
    rng = np.random.default_rng(1)
    end = pd.Timestamp.now("UTC").tz_localize(None).floor("D") + pd.Timedelta(hours=23)
    times = pd.date_range(end - pd.Timedelta(days=cfg.LIVE_PAST_DAYS + 1) + pd.Timedelta(hours=1), end, freq="h")

    def get(url, params=None, **kw):
        calls.append((url, params))
        names = params["hourly"].split(",")
        n_sites = len(str(params["latitude"]).split(","))
        out = []
        for _ in range(n_sites):
            base = 9 + 5 * np.sin(np.arange(len(times)) / 9)
            data = {"time": times.strftime("%Y-%m-%dT%H:%M").tolist()}
            for name in names:
                if "wave_height" in name:
                    v = np.clip(base * 0.2 + rng.normal(0, 0.1, len(times)), 0.2, None)
                elif "wave_period" in name:
                    v = np.full(len(times), 6.0)
                elif "direction" in name:
                    v = np.full(len(times), 220.0)
                elif "pressure" in name:
                    v = 1000 + 5 * np.sin(np.arange(len(times)) / 20)
                elif "temperature" in name:
                    v = np.full(len(times), 8.0)
                else:
                    v = np.clip(base + rng.normal(0, 0.5, len(times)), 0.5, None)
                data[name] = v.round(2).tolist()
            out.append({"hourly": data})
        return FakeResponse(out if n_sites > 1 else out[0])

    return get


@pytest.fixture
def live_app(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(live_data.requests, "get", fake_get_factory(calls))
    monkeypatch.setattr(cfg, "LIVE_LOG_PATH", tmp_path / "log.csv")
    import streamlit as st
    st.cache_resource.clear()
    st.cache_data.clear()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240)
    at.session_state["mode"] = "Live"
    at.run()
    return at, calls, tmp_path


def test_live_mode_forecasts_every_site_from_two_requests(live_app):
    at, calls, tmp_path = live_app
    assert not at.exception, [e.value for e in at.exception]
    assert len(calls) == 2
    assert not at.sidebar.error, [e.value for e in at.sidebar.error]
    assert any("Latest complete hour" in c.value for c in at.sidebar.caption)
    log = pd.read_csv(tmp_path / "log.csv")
    assert log["site"].nunique() == len(cfg.SITES) and log[["p_normal", "p_warning", "p_critical"]].sum(axis=1).round(3).eq(1).all()


def test_live_mode_falls_back_to_replay_when_open_meteo_is_down(monkeypatch):
    def down(*a, **k):
        raise live_data.requests.ConnectionError("no network")
    monkeypatch.setattr(live_data.requests, "get", down)
    import streamlit as st
    st.cache_resource.clear()
    st.cache_data.clear()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240)
    at.session_state["mode"] = "Live"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("could not be reached" in e.value for e in at.sidebar.error)
