"""Measure how much the model loses when its inputs come from forecast models instead of reanalysis.

The model was trained on Open-Meteo reanalysis (ERA5). The live tab feeds it values from Open-Meteo forecast
models. This script closes that gap with data: it downloads archived forecast-model values for the held-out
2026 period from the Open-Meteo historical forecast API, builds the model inputs from them with the same
feature code, and scores the model against the same labels as the reanalysis test. It reports the difference in
macro-F1 and Critical recall, and the bias of the raw wind and wave values.

Usage:
    python src/live_shift_check.py                  # uses models/ and data/raw/north_sea_metocean.csv
    python src/live_shift_check.py --model-dir models --start 2026-01-01 --end 2026-11-10

Downloads are cached as JSON in data/raw/live_shift/, so an interrupted run resumes.

Open-source credit: data comes from the Open-Meteo historical forecast and marine APIs (https://open-meteo.com,
CC BY 4.0), called with requests. The comparison code is our own, using pandas, NumPy and scikit-learn.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap_ci
import config as cfg
import labels
import live

HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
CACHE_DIR = cfg.RAW_DIR / "live_shift"
OUT_NAME = "live_shift.json"
COMPARED = ("wind_speed_100m", "wind_gusts_10m", "wave_height", "wave_period")


def windows(start, end, days=90):
    """Consecutive (start, end) date strings that cover start..end in blocks of at most `days` days."""
    a, b, out = pd.Timestamp(start), pd.Timestamp(end), []
    while a <= b:
        z = min(a + pd.Timedelta(days=days - 1), b)
        out.append((a.strftime("%Y-%m-%d"), z.strftime("%Y-%m-%d")))
        a = z + pd.Timedelta(days=1)
    return out


def cached_json(path, url, params, fetch):
    """Read the JSON cache file if present, otherwise download it and save it."""
    if path.exists():
        return json.loads(path.read_text())
    data = fetch(url, params)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data


def fetch_history(sites, start, end, cache_dir=CACHE_DIR, fetch=live.get_json, pause=0.5):
    """Archived forecast-model hourly values for every site, in the training column layout."""
    frames = []
    for site, (lat, lon) in sites.items():
        parts = []
        for a, b in windows(start, end):
            common = dict(latitude=lat, longitude=lon, timezone="UTC", start_date=a, end_date=b)
            atm = cached_json(Path(cache_dir) / f"{site}_{a}_atm.json", HIST_FORECAST_URL,
                              dict(common, hourly=cfg.ATM_VARS, wind_speed_unit="ms"), fetch)
            mar = cached_json(Path(cache_dir) / f"{site}_{a}_mar.json", cfg.MAR_FORECAST_URL,
                              dict(common, hourly=cfg.MAR_VARS), fetch)
            part = pd.DataFrame(atm["hourly"]).merge(pd.DataFrame(mar["hourly"]), on="time", how="left")
            part["grid_lat"], part["grid_lon"] = mar.get("latitude"), mar.get("longitude")
            parts.append(part)
            time.sleep(pause)
        df = pd.concat(parts, ignore_index=True)
        df["time"] = pd.to_datetime(df["time"])
        df["site"] = site
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def feature_frame(df, feature_set):
    """Model inputs for every site and hour, without targets."""
    return pd.concat([g.reset_index() for g in labels.site_features(df, feature_set).values()], ignore_index=True)


def input_bias(era, fc):
    """Per variable: mean difference (forecast minus reanalysis), mean absolute difference and correlation."""
    m = era.merge(fc, on=["site", "time"], suffixes=("_era", "_fc"))
    rows = {}
    for c in COMPARED:
        if f"{c}_era" in m and f"{c}_fc" in m:
            pair = m[[f"{c}_era", f"{c}_fc"]].dropna()
            if len(pair) > 2:
                d = pair[f"{c}_fc"] - pair[f"{c}_era"]
                rows[c] = dict(hours=int(len(pair)), bias=float(d.mean()), mae=float(d.abs().mean()),
                               corr=float(pair.corr().iloc[0, 1]))
    return rows


def macro_f1_and_critical_recall(y, pred):
    """Macro-F1 and Critical recall from labels and predictions (classes 0, 1, 2)."""
    cm = confusion_matrix(y, pred, labels=[0, 1, 2]).astype(np.int64)
    f1, rec = bootstrap_ci.metrics_from_cm(cm)
    return float(f1), float(rec), cm.tolist()


def score_inputs(truth, fc_feat, model, scaler, features):
    """Score the model on reanalysis inputs and on forecast inputs for the same site-hours.

    `truth` is the labelled reanalysis frame (features, y). Only hours whose forecast inputs are complete are used.
    """
    keep = fc_feat.dropna(subset=features)[["site", "time"] + features]
    m = truth.merge(keep, on=["site", "time"], suffixes=("", "_fc"))
    if m.empty:
        raise live.LiveDataError("No overlapping hours with complete forecast inputs.")
    y = m["y"].to_numpy().astype(int)
    era_x = m[features].to_numpy(dtype=float)
    fc_x = m[[f"{c}_fc" for c in features]].to_numpy(dtype=float)
    out = dict(hours=int(len(m)))
    for name, x in (("reanalysis_inputs", era_x), ("forecast_inputs", fc_x)):
        f1, rec, cm = macro_f1_and_critical_recall(y, model.predict(scaler.transform(
            pd.DataFrame(x, columns=features))))
        out[name] = dict(macro_f1=f1, critical_recall=rec, confusion=cm)
    out["change_macro_f1"] = out["forecast_inputs"]["macro_f1"] - out["reanalysis_inputs"]["macro_f1"]
    out["change_critical_recall"] = out["forecast_inputs"]["critical_recall"] - out["reanalysis_inputs"]["critical_recall"]
    return out


def run(era_df, fc_df, model, scaler, features, feature_set, th=None, test_start=None):
    """Full comparison on the test period. Returns a result dictionary."""
    th = th or cfg.THRESHOLD_SETS[cfg.ACTIVE_THRESHOLDS]
    start = pd.Timestamp(test_start or cfg.TEST_START)
    truth = labels.build(era_df, th, feature_set)
    truth = truth[truth["time"] >= start]
    positions = {s: (float(g["grid_lat"].iloc[0]), float(g["grid_lon"].iloc[0])) for s, g in era_df.groupby("site")}
    fc_df = live.match_training_positions(fc_df, positions)
    fc_feat = feature_frame(fc_df, feature_set)
    result = score_inputs(truth, fc_feat, model, scaler, features)
    result["input_bias"] = input_bias(era_df, fc_df)
    result["period"] = [str(start.date()), str(fc_df["time"].max().date())]
    return result


def print_report(res):
    """Readable summary for the console."""
    print(f"Period {res['period'][0]} to {res['period'][1]}, {res['hours']:,} site-hours with complete forecast inputs\n")
    print(f"{'inputs':<20}{'macro-F1':>10}{'Critical recall':>18}")
    for k in ("reanalysis_inputs", "forecast_inputs"):
        print(f"{k:<20}{res[k]['macro_f1']:>10.3f}{res[k]['critical_recall']:>18.3f}")
    print(f"{'change':<20}{res['change_macro_f1']:>+10.3f}{res['change_critical_recall']:>+18.3f}\n")
    print(pd.DataFrame(res["input_bias"]).T.round(3).to_string())


def main():
    """Download archived forecasts, compare, print and save."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model-dir", default=str(cfg.MODELS_DIR))
    p.add_argument("--start", default=cfg.TEST_START)
    p.add_argument("--end", default=cfg.LAST_DATE)
    a = p.parse_args()
    if not cfg.CSV_PATH.exists():
        raise SystemExit(f"{cfg.CSV_PATH} not found.")
    d = Path(a.model_dir)
    model, scaler, features = joblib.load(d / "best_model.joblib"), joblib.load(d / "scaler.joblib"), joblib.load(d / "features.joblib")
    feature_set = json.load(open(d / "results.json")).get("feature_set", "base")
    era = pd.read_csv(cfg.CSV_PATH, parse_dates=["time"])
    history_start = (pd.Timestamp(a.start) - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    try:
        fc = fetch_history(cfg.SITES, history_start, a.end)
    except live.LiveDataError as exc:
        raise SystemExit(f"Download failed: {exc}. Run again to resume from the cache.")
    res = run(era, fc, model, scaler, features, feature_set, test_start=a.start)
    print_report(res)
    out = d / OUT_NAME
    out.write_text(json.dumps(res, indent=2))
    print("\nSaved", out)


if __name__ == "__main__":
    main()
