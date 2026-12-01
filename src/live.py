"""Live conditions from the Open-Meteo forecast and marine APIs, and a hazard assessment for every site.

The training data came from Open-Meteo reanalysis. Live data comes from its forecast models, which share
the variables and units but not the exact values, so live results carry a small, unmeasured shift. Recent
past hours give the history the features need, and the hours after `now` give the weather model's own
forecast of the next six hours, which is reported next to the model's call.

Open-source credit: data comes from the Open-Meteo forecast and marine APIs (https://open-meteo.com, CC BY 4.0),
called with requests. The code is our own.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import labels

CLASS_NAMES = ["Normal", "Warning", "Critical"]


class LiveDataError(RuntimeError):
    """Raised when live data cannot be fetched or is incomplete."""


def get_json(url, params, session=None, tries=2, pause=2.0):
    """GET with one retry. Raises LiveDataError on failure."""
    session = session or requests
    last = "no response"
    for k in range(tries):
        try:
            r = session.get(url, params=params, timeout=30, headers={"User-Agent": cfg.USER_AGENT})
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
        except requests.RequestException as exc:
            last = f"{type(exc).__name__}"
        time.sleep(pause * (k + 1))
    raise LiveDataError(f"{url} failed: {last}")


def fetch_site(site, lat, lon, session=None, past_days=None, forecast_days=None):
    """Hourly atmosphere and wave data for one site, recent past plus forecast, in the training column layout."""
    common = dict(latitude=lat, longitude=lon, timezone="UTC", past_days=past_days or cfg.LIVE_PAST_DAYS,
                  forecast_days=forecast_days or cfg.LIVE_FORECAST_DAYS)
    atm = get_json(cfg.ATM_FORECAST_URL, dict(common, hourly=cfg.ATM_VARS, wind_speed_unit="ms"), session)
    mar = get_json(cfg.MAR_FORECAST_URL, dict(common, hourly=cfg.MAR_VARS), session)
    df = pd.DataFrame(atm["hourly"]).merge(pd.DataFrame(mar["hourly"]), on="time", how="left")
    df["time"] = pd.to_datetime(df["time"])
    df["site"] = site
    df["grid_lat"], df["grid_lon"] = mar.get("latitude"), mar.get("longitude")
    return df


def fetch_all(sites=None, session=None, pause=0.3):
    """Fetch every site. All sites are needed because the model uses summaries of the other sites."""
    frames = []
    for site, (lat, lon) in (sites or cfg.SITES).items():
        frames.append(fetch_site(site, lat, lon, session))
        time.sleep(pause)
    return pd.concat(frames, ignore_index=True)


def current_hour(now=None):
    """The latest full UTC hour, as a naive timestamp like the training data."""
    t = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t.floor("h")


def site_positions(sample):
    """Training-time site_lat and site_lon for each site, taken from the test sample."""
    return {s: (float(g["site_lat"].iloc[0]), float(g["site_lon"].iloc[0])) for s, g in sample.groupby("site")
            if "site_lat" in g.columns}


def match_training_positions(df, positions):
    """Replace the live grid position with the position the model saw in training, so site features line up."""
    df = df.copy()
    for s, (la, lo) in positions.items():
        m = df["site"] == s
        df.loc[m, "grid_lat"], df.loc[m, "grid_lon"] = la, lo
    return df


def forecast_class(df, now, th, horizon=cfg.HORIZON):
    """Class implied by applying the limits directly to the weather model's next `horizon` hours, per site."""
    out = {}
    for s, g in df.groupby("site"):
        nxt = g[(g["time"] > now) & (g["time"] <= now + pd.Timedelta(hours=horizon))]
        if len(nxt) < horizon or nxt[[th["wind_col"], "wave_height"]].isna().any().any():
            continue
        out[s] = int(labels.label_from(np.array([nxt[th["wind_col"]].max()]), np.array([nxt["wave_height"].max()]), th)[0])
    return out


def assess(df, model, scaler, features, feature_set, medians, th, now=None, positions=None):
    """Per-site model probabilities and the weather model's own next-six-hour class.

    Returns (table, rows, now). `table` has one line per site, `rows` holds the model inputs per site.
    """
    now = current_hour(now)
    if positions:
        df = match_training_positions(df, positions)
    rows = labels.live_features(df, features, feature_set, now)
    if rows.empty:
        raise LiveDataError("Not enough recent data to build the model inputs.")
    proba = model.predict_proba(scaler.transform(rows[features]))
    fc = forecast_class(df, now, th)
    now_rows = df[df["time"] == now].set_index("site")
    table = pd.DataFrame({"site": rows.index, "p_normal": proba[:, 0], "p_warning": proba[:, 1], "p_critical": proba[:, 2]})
    table["model_class"] = proba.argmax(axis=1)
    table["forecast_class"] = table["site"].map(fc)
    for c in ("wind_speed_100m", "wind_gusts_10m", "wave_height", "wave_period", "surface_pressure"):
        table[c] = table["site"].map(now_rows[c]) if c in now_rows.columns else np.nan
    return table, rows, now
