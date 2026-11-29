"""Offline tests of live features and the live assessment, with a fake HTTP session."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import config as cfg
import labels
import live
import train_models as tm
from test_labels import synthetic


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def json(self):
        return self.payload


class FakeSession:
    """Serves hourly data for any request, built from a synthetic frame."""

    def __init__(self, df, fail=False):
        self.df, self.fail, self.calls = df, fail, 0

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls += 1
        if self.fail:
            return FakeResponse({}, 500)
        t = pd.date_range(pd.Timestamp("2026-11-20 00:00"), periods=96, freq="h")
        rng = np.random.default_rng(int(params["latitude"] * 100))
        names = params["hourly"].split(",")
        hourly = {"time": [x.strftime("%Y-%m-%dT%H:%M") for x in t]}
        for n in names:
            hourly[n] = (rng.uniform(0, 360, 96) if "direction" in n else rng.uniform(3, 14, 96)).tolist()
        return FakeResponse({"latitude": params["latitude"] + 0.01, "longitude": params["longitude"], "hourly": hourly})


def test_live_features_equal_training_features():
    df = synthetic(end="2025-03-31")
    feats_df = labels.build(df, feature_set="extended")
    feats = labels.feature_columns(feats_df)
    now = pd.Timestamp("2025-03-20 10:00")
    live_rows = labels.live_features(df, feats, "extended", now)
    ref = feats_df[feats_df["time"] == now].set_index("site")[feats].astype(float)
    pd.testing.assert_frame_equal(live_rows.sort_index(), ref.sort_index(), check_names=False)


def test_live_features_ignore_later_data():
    df = synthetic(end="2025-03-31")
    feats = labels.feature_columns(labels.build(df, feature_set="extended"))
    now = pd.Timestamp("2025-03-20 10:00")
    a = labels.live_features(df, feats, "extended", now)
    altered = df.copy()
    altered.loc[altered["time"] > now, ["wind_speed_100m", "wave_height"]] *= 5
    pd.testing.assert_frame_equal(a, labels.live_features(altered, feats, "extended", now))


def test_fetch_all_layout_and_errors():
    sess = FakeSession(None)
    df = live.fetch_all({"A": (55.0, 1.0), "B": (56.0, 2.0)}, session=sess, pause=0)
    assert set(df["site"]) == {"A", "B"} and {"wave_height", "grid_lat", "wind_gusts_10m"} <= set(df.columns)
    assert df["time"].dtype.kind == "M"
    with pytest.raises(live.LiveDataError):
        live.get_json("http://x", {}, FakeSession(None, fail=True), pause=0)


def test_assess_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(cfg, "TEST_SAMPLE_PATH", tmp_path / "s.csv")
    import joblib
    tm.run(synthetic(), "cited", quick=True, feature_set="extended")
    model, sc, feats, med = (joblib.load(tmp_path / f) for f in ("best_model.joblib", "scaler.joblib", "features.joblib", "feature_medians.joblib"))
    sample = pd.read_csv(tmp_path / "s.csv", parse_dates=["time"])
    sites = {"A": (55.0, 1.0), "B": (56.0, 2.0)}
    df = live.fetch_all(sites, session=FakeSession(None), pause=0)
    pos = live.site_positions(sample)
    assert set(pos) == {"A", "B"}
    table, rows, now = live.assess(df, model, sc, feats, "extended", med, cfg.THRESHOLD_SETS["cited"], now="2026-11-21 12:00", positions=pos)
    assert now == pd.Timestamp("2026-11-21 12:00") and len(table) == 2
    assert np.allclose(table[["p_normal", "p_warning", "p_critical"]].sum(axis=1), 1)
    assert table["forecast_class"].isin([0, 1, 2]).all()
    assert (rows["site_lat"] == 55.0).any() or (rows["site_lat"] == sample["site_lat"].iloc[0]).any()


def test_current_hour_handles_timezones():
    assert live.current_hour("2026-11-21 12:34") == pd.Timestamp("2026-11-21 12:00")
    assert live.current_hour(pd.Timestamp("2026-11-21 12:34", tz="UTC")) == pd.Timestamp("2026-11-21 12:00")
