import altair as alt
import pandas as pd
import streamlit as st

import app_core as core
import app_data
import config as cfg

facts = app_data.json_file(str(cfg.EDA_DIR / "eda_facts.json"))
if not facts:
    st.info("Run `python src/build_eda_summary.py` and commit `data/processed/eda` to show this page.",
            title="No data summary yet", icon=":material/pending:")
    st.stop()

with st.container(horizontal=True):
    st.metric("Hourly rows", f"{facts['rows']:,}", border=True)
    st.metric("Sites", len(facts["sites"]), border=True)
    st.metric("Period", f"{facts['first_hour'][:4]} to {facts['last_hour'][:4]}", border=True)
    st.metric("Safety documents", f"{facts.get('documents', 0):,}", border=True)
st.caption("Weather from Open-Meteo (ERA5 reanalysis and ERA5-Ocean waves). Safety text from MAIB, HSE and other public pages.")

monthly = app_data.csv_file(str(cfg.EDA_DIR / "eda_monthly.csv"))
if monthly is not None:
    st.subheader("Seasonal pattern by site", anchor=False)
    measures = {"wind_mean": "Mean wind at 100 m (m/s)", "wave_mean": "Mean wave height (m)",
                "wave_p95": "95th percentile wave height (m)", "gust_p95": "95th percentile gust (m/s)"}
    measure = st.segmented_control("Measure", list(measures), default="wave_p95", format_func=measures.get, required=True)
    st.altair_chart(alt.Chart(monthly).mark_line(point=True).encode(
        x=alt.X("month:O", title="Month"), y=alt.Y(f"{measure}:Q", title=measures[measure], scale=alt.Scale(zero=False)),
        color=alt.Color("site:N", title=None), tooltip=["site", "month", alt.Tooltip(f"{measure}:Q", format=".2f")]).properties(height=300),
        alt=f"{measures[measure]} by month for each site")
    st.caption("Winter months are rougher at every site, so month of year and hour of day are model inputs, "
               "and the test year covers a whole season cycle.")

share = app_data.csv_file(str(cfg.EDA_DIR / "eda_class_share.csv"))
if share is not None:
    st.subheader("Class balance", anchor=False)
    site = st.selectbox("Site", ["All sites"] + sorted(share["site"].unique()), format_func=lambda s: s if s == "All sites" else core.site_label(s))
    s = share if site == "All sites" else share[share["site"] == site]
    s = s.groupby(["year", "class"], as_index=False)["hours"].sum()
    s["share"] = s["hours"] / s.groupby("year")["hours"].transform("sum")
    st.altair_chart(alt.Chart(s).mark_bar().encode(
        x=alt.X("year:O", title=None), y=alt.Y("share:Q", axis=alt.Axis(format="%"), title="Share of hours"),
        color=alt.Color("class:N", scale=alt.Scale(domain=core.CLASS_NAMES, range=core.CLASS_COLORS), title=None),
        order=alt.Order("class:N"), tooltip=["year", "class", alt.Tooltip("share:Q", format=".1%"), alt.Tooltip("hours:Q", format=",")]).properties(height=280),
        alt="Share of Normal, Warning and Critical hours by year")
    st.caption("Normal dominates and Critical is the smallest class, so accuracy alone would mislead. "
               "The project reports macro-F1 and Critical recall.")

corr = app_data.csv_file(str(cfg.EDA_DIR / "eda_corr.csv"))
if corr is not None:
    st.subheader("Wave height correlation between sites", anchor=False)
    long = corr.rename_axis("a").reset_index().melt(id_vars="a", var_name="b", value_name="correlation")
    base = alt.Chart(long).encode(x=alt.X("b:N", title=None), y=alt.Y("a:N", title=None))
    st.altair_chart(base.mark_rect().encode(color=alt.Color("correlation:Q", scale=alt.Scale(scheme="blues", domain=[0.5, 1]), legend=None),
                                            tooltip=["a", "b", alt.Tooltip("correlation:Q", format=".2f")])
                    + base.mark_text(fontSize=11).encode(text=alt.Text("correlation:Q", format=".2f"),
                                                         color=alt.condition("datum.correlation > 0.8", alt.value("white"), alt.value("black"))),
                    alt="Correlation of wave height between the eight sites")
    st.caption("Nearby sites move together, so results across sites should not be read as independent trials.")

corpus = app_data.csv_file(str(cfg.EDA_DIR / "eda_corpus.csv"))
if corpus is not None:
    st.subheader("Safety corpus", anchor=False)
    st.dataframe(corpus, hide_index=True, alt="Documents in the safety corpus by source and type")
    st.caption(f"{facts.get('core_documents', 0)} documents ({facts.get('core_chunks', 0):,} passages) form the offshore-focused core that the copilot searches by default.")
