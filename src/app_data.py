"""Cached loaders shared by the app pages."""

import importlib.util

import numpy as np
import pandas as pd
import streamlit as st

import app_core as core
import config as cfg
import copilot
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


def dense_available():
    """True when embeddings exist and the MiniLM library is installed, so dense and hybrid search can run."""
    return cfg.EMBEDDINGS_PATH.exists() and importlib.util.find_spec("sentence_transformers") is not None


@st.cache_resource(show_spinner="Loading the safety corpus...")
def search(all_documents=False, with_embeddings=False):
    """Retrievers over the offshore-focused or all documents, and the search methods they support.

    The MiniLM encoder is loaded only when asked for and installed. Otherwise search is keyword (BM25) only.
    """
    chunks = retrieval.load_chunks()
    embeddings, encode = None, None
    if with_embeddings and dense_available():
        try:
            encode = retrieval.load_encoder()
            embeddings = np.load(cfg.EMBEDDINGS_PATH)
        except Exception:
            encode, embeddings = None, None
    return copilot.core_retriever(chunks, embeddings, encode, core_only=not all_documents)


@st.cache_data
def csv_file(path):
    """A small CSV summary file as a DataFrame, or None if it does not exist yet."""
    try:
        return pd.read_csv(path, index_col=0) if str(path).endswith("eda_corr.csv") else pd.read_csv(path)
    except OSError:
        return None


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
