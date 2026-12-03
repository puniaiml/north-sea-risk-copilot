"""North Sea Risk Copilot: Streamlit entry point.

Run with:
    streamlit run app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import app_core as core  # noqa: E402
import app_data  # noqa: E402
import config as cfg  # noqa: E402
import live_data  # noqa: E402

st.set_page_config(page_title="North Sea Risk Advisory Copilot", page_icon=":material/waves:", layout="wide")

page = st.navigation(
    [
        st.Page("app_pages/forecast.py", title="Risk forecast", icon=":material/thunderstorm:", default=True,
                help="Forecast of the worst conditions in the next 6 hours for one site and hour, "
                     "with the reasons behind it and what actually happened."),
        st.Page("app_pages/guidance.py", title="Safety guidance", icon=":material/menu_book:",
                help="Ask a question or follow the forecast hazard. Answers are sentences copied from HSE, MAIB "
                     "and other guidance, with numbered sources and links, or a clear note that nothing was found."),
        st.Page("app_pages/performance.py", title="Model performance", icon=":material/monitoring:",
                help="Test-year results of every model against persistence, by site and month, "
                     "with bootstrap confidence intervals."),
        st.Page("app_pages/data.py", title="Data", icon=":material/database:",
                help="The weather data and safety corpus behind the copilot: seasons, class balance, "
                     "site correlation and corpus contents."),
        st.Page("app_pages/about.py", title="About", icon=":material/info:",
                help="Data sources, thresholds, method and limitations."),
    ],
    position="top",
)

df = app_data.sample()
MODES = ["Test replay", "Live"]

with st.sidebar:
    st.header("North Sea Risk Advisory Copilot")
    st.segmented_control("Data", MODES, key="mode", default=MODES[0], required=True, persist_state="session",
                         help="Test replay: saved hours from the 2026 test year, with known outcomes. "
                              "Live: the latest complete hour from Open-Meteo.")
    live = None
    if st.session_state.mode == "Live":
        try:
            live = app_data.live()
        except live_data.LiveDataError as exc:
            st.error(f"{exc} Showing test replay instead.", icon=":material/cloud_off:")

    sites = sorted(df["site"].unique())
    if "site" not in st.session_state:
        st.session_state.site = sites[0]
    st.selectbox("Location", sites, key="site", format_func=core.site_label, persist_state="session")
    if live and st.session_state.site not in set(live["rows"]["site"]):
        st.warning("Live data for this location is incomplete. Showing test replay instead.")
        live = None

if live:
    with st.sidebar:
        st.session_state.view = dict(time=live["hour"].strftime("%Y-%m-%d %H:%M"), source=live["source"])
        st.caption(f"Latest complete hour: **{core.time_label(live['hour'])} UTC**. Fetched from "
                   f"[Open-Meteo](https://open-meteo.com) at {live['fetched']:%H:%M} UTC and refreshed every "
                   f"{cfg.LIVE_CACHE_S // 60} minutes.")
        st.button("Refresh now", icon=":material/refresh:", type="tertiary", on_click=app_data.live.clear)
        if live["log_error"]:
            st.caption(f":material/warning: {live['log_error']}")
    page.run()
    st.stop()

with st.sidebar:
    site_rows = df[df["site"] == st.session_state.site]
    masks = core.outcome_masks(site_rows)
    # Set on every run, or the closed dropdown keeps the previous location's count.
    st.session_state.hour_filter = st.session_state.get("hour_filter", "All")
    st.selectbox("Filter hours by outcome", list(masks), key="hour_filter", persist_state="session",
                 format_func=lambda name: f"{name} ({int(masks[name].sum())})",
                 help="Uses actual outcomes, for reviewing the model only. Missed Critical: actually Critical, "
                      "but forecast lower. False alarm: forecast Critical, actually lower.")

    rows = site_rows[masks[st.session_state.hour_filter]]
    if rows.empty:
        st.warning(f"{core.EMPTY_OUTCOME[st.session_state.hour_filter]} at this location. Showing all hours.")
        rows = site_rows

    options = rows["time"].dt.strftime("%Y-%m-%d %H:%M").tolist()
    if st.session_state.get("time") not in options:
        st.session_state.time = options[-1]
    st.selectbox("Hour (2026 test year)", options, key="time",
                 format_func=core.time_label, persist_state="session",
                 help="Defaults to the latest hour in the sample for this site.")
    st.caption(f"{len(options)} of {len(site_rows)} sampled hours. "
               "The model was trained and chosen on earlier years. 2026 was held out of training.")
    st.session_state.view = dict(time=st.session_state.time, source=app_data.TEST)

page.run()
