"""Offline tests of the forecast-versus-reanalysis comparison."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as cfg
import labels
import live
import live_shift_check as lsc

SITES = {"A": (58.0, -2.0), "B": (54.0, 1.0)}


def synthetic(noise, seed):
    """Two sites of hourly weather in early 2026. noise perturbs wind and waves to mimic a forecast model."""
    rng = np.random.default_rng(0)
    t = pd.date_range("2025-12-01", "2026-02-15 23:00", freq="h")
    base = 9 + 6 * np.sin(np.arange(len(t)) / 40) + np.convolve(rng.normal(0, 3, len(t)), np.ones(12) / 12, "same")
    jitter = np.random.default_rng(seed)
    frames = []
    for s, (la, lo) in SITES.items():
        w = np.clip(base + jitter.normal(0, noise, len(t)), 0.5, None)
        frames.append(pd.DataFrame(dict(
            time=t, site=s, wind_speed_10m=w * 0.8, wind_speed_100m=w, wind_gusts_10m=w * 1.4, wind_direction_100m=180.0,
            temperature_2m=8.0, surface_pressure=1000.0, wave_height=np.clip(w * 0.18, 0.1, None), wave_period=6.0,
            wave_direction=200.0, grid_lat=la, grid_lon=lo)))
    return pd.concat(frames, ignore_index=True)


class Scaler:
    def transform(self, x):
        return np.asarray(x, dtype=float)


class Model:
    """Predicts the class from the current wave height, so noisy inputs change its answers."""
    def __init__(self, idx):
        self.idx = idx

    def predict(self, x):
        h = x[:, self.idx]
        return np.where(h >= 2.0, 2, np.where(h >= 1.5, 1, 0))


def test_windows_cover_the_range_without_gaps():
    w = lsc.windows("2026-01-01", "2026-11-10", days=90)
    assert w[0][0] == "2026-01-01" and w[-1][1] == "2026-11-10"
    for (a, b), (c, d) in zip(w, w[1:]):
        assert pd.Timestamp(c) == pd.Timestamp(b) + pd.Timedelta(days=1)


def test_fetch_history_caches_and_returns_training_layout(tmp_path):
    calls = []

    def fake(url, params):
        calls.append(url)
        n = 24 * 3
        t = pd.date_range(params["start_date"], periods=n, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
        hourly = {"time": t}
        for c in (cfg.ATM_VARS if "historical" in url else cfg.MAR_VARS).split(","):
            hourly[c] = [1.0] * n
        return dict(hourly=hourly, latitude=params["latitude"], longitude=params["longitude"])

    df = lsc.fetch_history({"A": (58.0, -2.0)}, "2026-01-01", "2026-01-03", cache_dir=tmp_path, fetch=fake, pause=0)
    assert {"time", "site", "wind_speed_100m", "wave_height", "grid_lat"} <= set(df.columns) and len(df) == 72
    n_calls = len(calls)
    lsc.fetch_history({"A": (58.0, -2.0)}, "2026-01-01", "2026-01-03", cache_dir=tmp_path, fetch=fake, pause=0)
    assert len(calls) == n_calls


def test_identical_inputs_give_no_change_and_noisy_inputs_change_scores():
    era = synthetic(0.0, 1)
    feats = labels.feature_columns(labels.build(era, feature_set="base"))
    scaler, model = Scaler(), Model(feats.index("wave_height"))
    same = lsc.run(era, era.copy(), model, scaler, feats, "base", test_start="2026-01-01")
    assert same["change_macro_f1"] == 0 and same["change_critical_recall"] == 0
    assert same["input_bias"]["wave_height"]["corr"] > 0.999
    noisy = lsc.run(era, synthetic(2.5, 2), model, scaler, feats, "base", test_start="2026-01-01")
    assert noisy["hours"] > 100 and noisy["change_macro_f1"] != 0
    assert noisy["input_bias"]["wind_speed_100m"]["mae"] > 0.5


def test_no_overlap_raises():
    era = synthetic(0.0, 1)
    feats = labels.feature_columns(labels.build(era, feature_set="base"))
    late = era.assign(time=era["time"] + pd.Timedelta(days=400))
    try:
        lsc.run(era, late, Model(0), Scaler(), feats, "base", test_start="2026-01-01")
    except live.LiveDataError:
        return
    raise AssertionError("expected LiveDataError")
