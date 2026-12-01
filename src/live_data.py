"""Live inputs for the app from Open-Meteo, built into the same features as the training data.

Weather comes from the Open-Meteo forecast API and waves from its marine API, the live versions of the
historical sources used for training (https://open-meteo.com, free for non-commercial use, attribution
required). The marine API uses its current wave model, because ERA5-Ocean runs days behind. The data stays
in memory: nothing is added to the training or test files.

Forecasts are made for the latest complete hour, the most recent hour mark that has passed. Open-Meteo
labels each hour by its end, so gusts at 14:00 cover 13:00 to 14:00.

Every live forecast is appended to cfg.LIVE_LOG_PATH. Once its 6-hour window has passed, a later fetch
fills in what happened, so accuracy on live data can be measured.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import labels

LOG_COLUMNS = ["time", "site", "pred", "p_normal", "p_warning", "p_critical", "y_persist", "wind", "wave",
               "logged_at", "y"]


class LiveDataError(RuntimeError):
    """Live data could not be fetched or is incomplete. The message is shown to the user."""


def fetch(url, sites, hourly, **extra):
    """Hourly data for every site in one request: one JSON object per site, in site order."""
    params = dict(latitude=",".join(str(p[0]) for p in sites.values()),
                  longitude=",".join(str(p[1]) for p in sites.values()),
                  hourly=hourly, past_days=cfg.LIVE_PAST_DAYS, forecast_days=1, timezone="UTC", **extra)
    try:
        r = requests.get(url, params=params, timeout=cfg.LIVE_TIMEOUT_S, headers={"User-Agent": cfg.USER_AGENT})
    except requests.RequestException as exc:
        raise LiveDataError(f"Open-Meteo could not be reached ({type(exc).__name__}).") from exc
    if r.status_code != 200:
        raise LiveDataError(f"Open-Meteo returned an error (HTTP {r.status_code}).")
    obj = r.json()
    obj = obj if isinstance(obj, list) else [obj]
    if len(obj) != len(sites):
        raise LiveDataError(f"Open-Meteo returned {len(obj)} locations instead of {len(sites)}.")
    return obj


def to_frame(atm, mar, sites, positions):
    """One table of weather and waves for every site, laid out like the training CSV.

    positions maps each site to the (lat, lon) the model was trained with. The live wave grid is finer, so
    its own coordinates would change the site-position features.
    """
    frames = []
    for site, a, m in zip(sites, atm, mar):
        df = pd.DataFrame(a["hourly"]).merge(pd.DataFrame(m["hourly"]), on="time", how="left")
        df["site"] = site
        df["grid_lat"], df["grid_lon"] = positions[site]
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["time"] = pd.to_datetime(out["time"])
    return out


def fetch_recent(positions, sites=None):
    """The last cfg.LIVE_PAST_DAYS days and today, for every site: two requests in total."""
    sites = sites or cfg.SITES
    atm = fetch(cfg.LIVE_ATM_URL, sites, cfg.ATM_VARS, wind_speed_unit="ms")
    mar = fetch(cfg.MAR_URL, sites, cfg.MAR_VARS)
    return to_frame(atm, mar, sites, positions)


def latest_hour(now=None):
    """The latest complete hour in UTC, without a time zone like the data."""
    now = pd.Timestamp.now("UTC") if now is None else pd.Timestamp(now)
    if now.tzinfo is not None:
        now = now.tz_convert("UTC").tz_localize(None)
    return now.floor("h")


def features_at(raw, hour, feature_set, features, th):
    """Model inputs for every site at one hour. A site with any input missing is left out.

    Later hours are removed first, so only data up to the hour is used, as in training.
    """
    raw = raw[raw["time"] <= hour]
    d = pd.concat([g.reset_index() for g in labels.site_features(raw, feature_set).values()], ignore_index=True)
    d = d[d["time"] == hour].dropna(subset=list(features))
    d["y_persist"] = labels.label_from(d[th["wind_col"]].to_numpy(), d["wave_height"].to_numpy(), th)
    d["y"] = np.nan
    return d.reset_index(drop=True)


def observed_outcomes(raw, hour, th):
    """The actual class for every site and hour whose 6-hour window has passed by `hour`."""
    parts = []
    for site, g in raw[raw["time"] <= hour].groupby("site"):
        g = labels.regular(g)
        y, _ = labels.targets(g, th)
        parts.append(pd.DataFrame({"site": site, "time": g.index, "y": y}))
    out = pd.concat(parts, ignore_index=True)
    return out[out["y"] >= 0].reset_index(drop=True)


def read_log(path=None):
    """The live forecast log, or an empty one."""
    path = Path(path or cfg.LIVE_LOG_PATH)
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    log = pd.read_csv(path, parse_dates=["time", "logged_at"])
    return log.reindex(columns=LOG_COLUMNS)


def update_log(forecasts, observed, th, path=None, now=None):
    """Add new forecasts to the log and fill in outcomes that are now known. Returns the updated log."""
    path = Path(path or cfg.LIVE_LOG_PATH)
    key = ["site", "time"]
    log = read_log(path)
    new = forecasts.assign(wind=forecasts[th["wind_col"]], wave=forecasts["wave_height"],
                           logged_at=latest_hour(now) if now is None else pd.Timestamp(now), y=np.nan)
    new = new[LOG_COLUMNS]
    new = new[~new.set_index(key).index.isin(log.set_index(key).index)]
    log = pd.concat([log, new], ignore_index=True) if len(log) else new.reset_index(drop=True)
    known = observed.set_index(key)["y"]
    idx = log.set_index(key).index
    fill = log["y"].isna().to_numpy() & idx.isin(known.index)
    log.loc[fill, "y"] = known.reindex(idx[fill]).to_numpy()
    log = log.sort_values(key[::-1]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    log.to_csv(tmp, index=False)
    tmp.replace(path)
    return log


def log_summary(log):
    """Counts and scores for logged forecasts whose outcome is known, or None if there are none yet."""
    done = log.dropna(subset=["y"])
    if done.empty:
        return None
    y, pred, persist = (done[c].astype(int) for c in ("y", "pred", "y_persist"))
    crit = y == 2
    return dict(logged=len(log), scored=len(done), accuracy=float((pred == y).mean()),
                persist_accuracy=float((persist == y).mean()), critical=int(crit.sum()),
                critical_caught=int((crit & (pred == 2)).sum()),
                critical_caught_persist=int((crit & (persist == 2)).sum()),
                first=done["time"].min(), last=done["time"].max())
