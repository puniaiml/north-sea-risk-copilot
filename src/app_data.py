"""Cached loaders shared by the app pages."""

import pandas as pd
import streamlit as st

import app_core as core
import config as cfg
import live_data
import retrieval

TEST = "test"  # source name of the saved test sample; a live source is named by its fetch time


@st.cache_resource(show_spinner="Loading the forecast model...")
def artifacts():
    """The deployed model and its saved files."""
    return core.load_artifacts(cfg.MODELS_DIR)


@st.cache_data(show_spinner="Scoring the test sample...")
def sample():
    """The 2026 test sample with model predictions added."""
    return core.add_predictions(artifacts(), core.load_sample())


@st.cache_resource(show_spinner="Loading the search index and MiniLM encoder (first run takes a minute)...")
def retrievers():
    """BM25, dense and hybrid search over the safety corpus."""
    return retrieval.load_retrievers()


@st.cache_data
def json_file(path):
    """A results file, or None if it does not exist yet."""
    return core.load_json(path)


@st.cache_data(ttl=cfg.LIVE_CACHE_S, show_spinner="Fetching live data from Open-Meteo...")
def live():
    """Forecasts at every site for the latest complete hour. Raises live_data.LiveDataError.

    Each fetch also adds the forecasts to the live log and fills in outcomes that are now known.
    """
    art = artifacts()
    pos = sample().groupby("site")[["site_lat", "site_lon"]].first()
    raw = live_data.fetch_recent({s: (r.site_lat, r.site_lon) for s, r in pos.iterrows()})
    fetched = pd.Timestamp.now("UTC").tz_localize(None)
    hour = live_data.latest_hour(fetched)
    rows = live_data.features_at(raw, hour, art.results["feature_set"], art.features, art.thresholds)
    if rows.empty:
        raise live_data.LiveDataError(f"Live data for {hour:%H:%M} UTC is not complete yet.")
    rows = core.add_predictions(art, rows)
    try:
        live_data.update_log(rows, live_data.observed_outcomes(raw, hour, art.thresholds), art.thresholds,
                             now=fetched)
        log_error = None
    except OSError as exc:
        log_error = f"The live forecast log could not be saved ({type(exc).__name__})."
    return dict(rows=rows, hour=hour, fetched=fetched, source=fetched.isoformat(), log_error=log_error)


def rows(source):
    """Every row of the saved test sample, or the live rows of one fetch."""
    return sample() if source == TEST else live()["rows"]


def view():
    """(time, source) chosen in the sidebar by app.py."""
    v = st.session_state.view
    return v["time"], v["source"]


def is_live():
    return view()[1] != TEST


def hour_rows():
    """Every site's row for the chosen hour."""
    time, source = view()
    df = rows(source)
    return df[df["time"] == pd.Timestamp(time)]


def current():
    """The forecast for the site and hour chosen in the sidebar."""
    return forecast(st.session_state.site, *view())


@st.cache_data(max_entries=500)
def forecast(site, time, source=TEST):
    """Prediction, explanation and suggested search text for one site and hour."""
    df = rows(source)
    row = df[(df["site"] == site) & (df["time"] == pd.Timestamp(time))].iloc[0]
    art = artifacts()
    pred = int(row["pred"])
    drive = core.drivers(art, row, pred)
    hazard = core.dominant_hazard(core.drivers(art, row, 2), row, art.thresholds)
    return dict(row=row, pred=pred, drivers=drive, hazard=hazard, query=core.hazard_query(pred, hazard),
                both=core.both_hazards(row, art.thresholds))
