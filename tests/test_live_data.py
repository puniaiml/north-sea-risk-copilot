"""Tests of live mode with made-up Open-Meteo responses, so no network is needed."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import app_core as core
import config as cfg
import labels
import live_data

TH = cfg.THRESHOLD_SETS["cited"]
ATM = cfg.ATM_VARS.split(",")
MAR = cfg.MAR_VARS.split(",")
TIMES = pd.date_range("2026-11-24", periods=72, freq="h")
POSITIONS = {s: (50.0 + i, float(i % 3)) for i, s in enumerate(cfg.SITES)}


def responses(times=TIMES, seed=0):
    """Weather and marine JSON lists shaped like Open-Meteo's multi-location reply."""
    rng = np.random.default_rng(seed)
    n = len(times)
    atm, mar = [], []
    for i, _ in enumerate(cfg.SITES):
        wind = np.abs(11 + 5 * np.sin(np.arange(n) / 9 + i) + rng.normal(0, 1, n))
        values = dict(wind_speed_10m=wind * 0.8, wind_speed_100m=wind, wind_gusts_10m=wind * 1.3,
                      wind_direction_100m=rng.uniform(0, 360, n), temperature_2m=8 + rng.normal(0, 1, n),
                      surface_pressure=1010 + np.cumsum(rng.normal(0, 0.3, n)),
                      wave_height=np.abs(1.4 + np.sin(np.arange(n) / 12 + i) + rng.normal(0, 0.1, n)),
                      wave_period=6 + rng.normal(0, 0.3, n), wave_direction=rng.uniform(0, 360, n))
        stamp = [t.strftime("%Y-%m-%dT%H:%M") for t in times]
        atm.append({"latitude": 0, "longitude": 0, "hourly": {"time": stamp, **{k: list(values[k]) for k in ATM}}})
        mar.append({"latitude": 0, "longitude": 0, "hourly": {"time": stamp, **{k: list(values[k]) for k in MAR}}})
    return atm, mar


@pytest.fixture(scope="module")
def art():
    return core.load_artifacts(cfg.MODELS_DIR)


@pytest.fixture(scope="module")
def raw():
    atm, mar = responses()
    return live_data.to_frame(atm, mar, cfg.SITES, POSITIONS)


def test_to_frame_matches_the_training_layout(raw):
    assert len(raw) == len(TIMES) * len(cfg.SITES)
    assert set(ATM + MAR + ["time", "site", "grid_lat", "grid_lon"]) <= set(raw.columns)
    assert raw.loc[raw["site"] == "BrentArea", "grid_lat"].eq(POSITIONS["BrentArea"][0]).all()


def test_live_features_equal_training_features(art, raw):
    hour = TIMES[50]
    live = live_data.features_at(raw, hour, "extended", art.features, TH).set_index("site")
    train = labels.build(raw, TH, "extended")
    train = train[train["time"] == hour].set_index("site")
    assert len(live) == len(cfg.SITES)
    assert np.allclose(live.loc[train.index, art.features].to_numpy(float),
                       train[art.features].to_numpy(float))
    assert (live.loc[train.index, "y_persist"] == train["y_persist"]).all()


def test_live_features_ignore_later_hours(art, raw):
    hour = TIMES[50]
    later = raw.copy()
    later.loc[later["time"] > hour, ["wind_speed_100m", "wave_height"]] = 99.0
    a = live_data.features_at(raw, hour, "extended", art.features, TH)
    b = live_data.features_at(later, hour, "extended", art.features, TH)
    assert np.allclose(a[art.features].to_numpy(float), b[art.features].to_numpy(float))


def test_site_with_missing_input_is_left_out(art, raw):
    hour = TIMES[50]
    gap = raw.copy()
    gap.loc[(gap["site"] == "EOWDC") & (gap["time"] == hour), "wave_height"] = np.nan
    gap.loc[(gap["site"] == "EOWDC") & (gap["time"] >= hour - pd.Timedelta(hours=3)), "wave_height"] = np.nan
    out = live_data.features_at(gap, hour, "extended", art.features, TH)
    assert "EOWDC" not in set(out["site"]) and len(out) == len(cfg.SITES) - 1


def test_predictions_on_live_rows(art, raw):
    out = core.add_predictions(art, live_data.features_at(raw, TIMES[50], "extended", art.features, TH))
    assert np.allclose(out[["p_normal", "p_warning", "p_critical"]].sum(axis=1), 1, atol=1e-5)


@pytest.mark.parametrize("now,hour", [("2026-11-26 14:20", "2026-11-26 14:00"),
                                      ("2026-11-26 14:20+01:00", "2026-11-26 13:00"),
                                      ("2026-11-26 14:00:00", "2026-11-26 14:00")])
def test_latest_hour(now, hour):
    assert live_data.latest_hour(now) == pd.Timestamp(hour)


class Reply:
    def __init__(self, status, body):
        self.status_code, self.body = status, body

    def json(self):
        return self.body


def test_fetch_errors_are_readable(monkeypatch):
    monkeypatch.setattr(live_data.requests, "get", lambda *a, **k: Reply(503, {}))
    with pytest.raises(live_data.LiveDataError, match="HTTP 503"):
        live_data.fetch("url", cfg.SITES, "x")
    monkeypatch.setattr(live_data.requests, "get", lambda *a, **k: Reply(200, [{}]))
    with pytest.raises(live_data.LiveDataError, match="1 locations"):
        live_data.fetch("url", cfg.SITES, "x")

    def down(*a, **k):
        raise live_data.requests.ConnectionError("no route")
    monkeypatch.setattr(live_data.requests, "get", down)
    with pytest.raises(live_data.LiveDataError, match="could not be reached"):
        live_data.fetch("url", cfg.SITES, "x")


def test_fetch_sends_every_site_in_one_request(monkeypatch):
    seen = {}

    def fake(url, params, **k):
        seen.update(params)
        return Reply(200, [{}] * len(cfg.SITES))
    monkeypatch.setattr(live_data.requests, "get", fake)
    live_data.fetch("url", cfg.SITES, "wave_height", wind_speed_unit="ms")
    assert len(seen["latitude"].split(",")) == len(cfg.SITES)
    assert seen["past_days"] == cfg.LIVE_PAST_DAYS and seen["wind_speed_unit"] == "ms"


def test_log_adds_forecasts_once_and_fills_outcomes(art, raw, tmp_path):
    path = tmp_path / "log.csv"
    first, later = TIMES[40], TIMES[50]
    rows = core.add_predictions(art, live_data.features_at(raw, first, "extended", art.features, TH))
    log = live_data.update_log(rows, live_data.observed_outcomes(raw, first, TH), TH, path, now=first)
    assert len(log) == len(cfg.SITES) and log["y"].isna().all()  # outcome not known yet
    log = live_data.update_log(rows, live_data.observed_outcomes(raw, later, TH), TH, path, now=later)
    assert len(log) == len(cfg.SITES) and log["y"].notna().all()  # no duplicates, outcomes filled
    truth = labels.build(raw, TH, "extended")
    truth = truth[truth["time"] == first].set_index("site")["y"]
    assert (log.set_index("site")["y"].astype(int) == truth.reindex(log["site"]).to_numpy()).all()
    s = live_data.log_summary(live_data.read_log(path))
    assert s["scored"] == len(cfg.SITES) and 0 <= s["accuracy"] <= 1


def test_empty_log_has_no_summary(tmp_path):
    assert live_data.log_summary(live_data.read_log(tmp_path / "none.csv")) is None
