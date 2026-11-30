"""North Sea Offshore Operations Risk & Safety Copilot (CS5079 Task 1).

Replays held-out 2026 hours: a hazard forecast for the next six hours, the main drivers, and cited
HSE and MAIB passages. It is a coursework prototype and not an operational safety system.
"""

import inspect
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import answer
import config as cfg
import copilot
import explain
import live
import retrieval

st.set_page_config(page_title="North Sea Risk Copilot", page_icon="🌊", layout="wide")

PLOT_KW = {"width": "stretch"} if "width" in inspect.signature(st.plotly_chart).parameters else {"use_container_width": True}
FRAME_KW = {"width": "stretch"} if "width" in inspect.signature(st.dataframe).parameters else {"use_container_width": True}
COLOURS = {"Normal": "#2a9d8f", "Warning": "#e9a23b", "Critical": "#d1495b"}
CONDITIONS = [("wind_speed_100m", "Wind 100 m", "m/s"), ("wind_gusts_10m", "Gusts 10 m", "m/s"), ("wave_height", "Wave height", "m"),
              ("wave_period", "Wave period", "s"), ("surface_pressure", "Pressure", "hPa"), ("temperature_2m", "Air temp", "°C")]
DISCLAIMER = ("Prototype for coursework. It forecasts when wind and wave limits are likely to be crossed in the next six hours, "
              "using reanalysis data and assumed limits. It does not predict accidents and must not be used for operational decisions.")


def plot(fig):
    """Draw a Plotly figure at full width."""
    st.plotly_chart(fig, **PLOT_KW)


def table(df, **kw):
    """Draw a dataframe at full width."""
    st.dataframe(df, hide_index=True, **FRAME_KW, **kw)


def read_json(path):
    """Parsed JSON file, or None if it does not exist."""
    path = Path(path)
    return json.load(open(path)) if path.exists() else None


def read_csv(path, **kw):
    """CSV file as a DataFrame, or None if it does not exist."""
    path = Path(path)
    return pd.read_csv(path, **kw) if path.exists() else None


@st.cache_resource(show_spinner="Loading model")
def load_model():
    """Model, scaler, feature list, training medians and the results file."""
    d = cfg.MODELS_DIR
    return (joblib.load(d / "best_model.joblib"), joblib.load(d / "scaler.joblib"), joblib.load(d / "features.joblib"),
            joblib.load(d / "feature_medians.joblib"), read_json(d / "results.json"))


@st.cache_data(show_spinner=False)
def load_sample():
    """The held-out test sample the app replays."""
    return pd.read_csv(cfg.TEST_SAMPLE_PATH, parse_dates=["time"])


METHOD_CHOICES = {"Best from the benchmark": None, "Keyword (BM25)": "bm25", "Embedding (dense)": "dense", "Hybrid (keyword + embedding)": "hybrid"}


@st.cache_resource(show_spinner="Loading safety corpus")
def load_search(all_documents=False, with_embeddings=False):
    """Retrievers over the offshore-focused documents or all documents, and the methods they support.

    The embedding model is loaded only when embeddings are requested and available.
    """
    chunks = retrieval.load_chunks()
    embeddings, encode = None, None
    if with_embeddings and cfg.EMBEDDINGS_PATH.exists():
        try:
            encode = retrieval.load_encoder()
            embeddings = np.load(cfg.EMBEDDINGS_PATH)
        except Exception:
            encode, embeddings = None, None
    return copilot.core_retriever(chunks, embeddings, encode, core_only=not all_documents)


def shift_note():
    """One sentence on the measured effect of forecast-model inputs, or a plain statement that it was not measured."""
    shift = read_json(cfg.MODELS_DIR / "live_shift.json") if (cfg.MODELS_DIR / "live_shift.json").exists() else None
    if not shift:
        return "Live values come from forecast models, so a small shift from the training data exists and has not been measured."
    r, f = shift["reanalysis_inputs"], shift["forecast_inputs"]
    return (f"Measured on {shift['hours']:,} held-out site-hours with archived forecast inputs: macro-F1 {f['macro_f1']:.3f} against "
            f"{r['macro_f1']:.3f} with reanalysis inputs, Critical recall {f['critical_recall']:.3f} against {r['critical_recall']:.3f}.")


def risk_badge(label, prob):
    """Coloured banner for the predicted class."""
    st.markdown(
        f"<div style='background:{COLOURS[label]};color:white;padding:14px 18px;border-radius:10px;font-size:1.4rem;"
        f"font-weight:600'>{label} risk in the next 6 hours <span style='font-weight:400;font-size:1rem'>"
        f"&nbsp;(model confidence {prob:.0%})</span></div>", unsafe_allow_html=True)


def drivers_chart(drivers):
    """Horizontal bars of the features that moved the predicted probability most."""
    d = drivers.iloc[::-1]
    fig = go.Figure(go.Bar(x=d.values, y=d.index, orientation="h", marker_color=["#d1495b" if v > 0 else "#2a9d8f" for v in d.values]))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Change in probability of the predicted class vs a typical value")
    return fig


@st.cache_data(ttl=cfg.LIVE_CACHE_S, show_spinner="Fetching live conditions")
def load_live():
    """Recent and forecast hourly data for every site from Open-Meteo."""
    return live.fetch_all()


@st.cache_resource(show_spinner=False)
def load_llm():
    """Optional language model for written answers, active only when an API key is configured."""

    def lookup(name):
        value = os.environ.get(name, "")
        if value:
            return value
        try:
            return str(st.secrets.get(name, "") or "")
        except Exception:
            return ""

    try:
        return answer.llm_from_settings(lookup)
    except Exception:
        return None


def conditions_panel(row):
    """Current conditions as metrics."""
    shown = [(k, n, u) for k, n, u in CONDITIONS if k in row.index]
    cols = st.columns(3)
    for i, (k, n, u) in enumerate(shown):
        cols[i % 3].metric(n, f"{row[k]:.1f} {u}")
    t = cfg.THRESHOLD_SETS[cfg.ACTIVE_THRESHOLDS]
    st.caption(f"Limits used: Warning from {t['wind_warn']} m/s wind at 100 m or {t['wave_warn']} m waves, "
               f"Critical from {t['wind_crit']} m/s or {t['wave_crit']} m.")


def class_bars(proba):
    """Bar chart of the three class probabilities."""
    fig = px.bar(x=copilot.CLASS_NAMES, y=proba, color=copilot.CLASS_NAMES, color_discrete_map=COLOURS)
    fig.update_layout(height=260, showlegend=False, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Probability", xaxis_title="")
    fig.update_yaxes(range=[0, 1])
    return fig


def forecast_figure(g, now):
    """Wind and wave height for the day before and the day after `now`, with the limits."""
    t = cfg.THRESHOLD_SETS[cfg.ACTIVE_THRESHOLDS]
    w = g[(g["time"] >= now - pd.Timedelta(hours=24)) & (g["time"] <= now + pd.Timedelta(hours=24))]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Wind at 100 m (m/s)", "Significant wave height (m)"))
    fig.add_trace(go.Scatter(x=w["time"], y=w[t["wind_col"]], mode="lines", name="Wind", line=dict(color="#4c78a8")), row=1, col=1)
    fig.add_trace(go.Scatter(x=w["time"], y=w["wave_height"], mode="lines", name="Waves", line=dict(color="#2a9d8f")), row=2, col=1)
    for row, warn, crit in ((1, t["wind_warn"], t["wind_crit"]), (2, t["wave_warn"], t["wave_crit"])):
        fig.add_hline(y=warn, line_dash="dash", line_color=COLOURS["Warning"], row=row, col=1)
        fig.add_hline(y=crit, line_dash="dash", line_color=COLOURS["Critical"], row=row, col=1)
    fig.add_shape(type="line", x0=now.to_pydatetime(), x1=now.to_pydatetime(), y0=0, y1=1, yref="paper", line=dict(color="#888", width=1))
    fig.update_layout(height=420, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def passage_cards(passages):
    """Numbered source passages with publisher, year, type and link."""
    for i, c in enumerate(passages, 1):
        year = copilot.year_of(c.get("date"))
        meta = ", ".join(x for x in (c.get("source", ""), str(year) if year else "date not recorded", copilot.source_kind(c.get("doc_type", ""))) if x)
        with st.expander(f"[{i}] {c.get('title', c['doc_id'])} ({meta})", expanded=i == 1):
            text = answer.clean(c["text"])
            st.write(text if len(text) < 900 else text[:900].rsplit(" ", 1)[0] + " ...")
            st.markdown(f"Source: [{c.get('source', 'link')}]({c['url']})")


EXAMPLES = [
    "When should crew transfers be suspended in high waves?",
    "What are the hazards of lifting operations in strong wind?",
    "What checks are needed before a helicopter lands on a platform in strong gusts?",
    "What lessons come from incidents during personnel transfer by gangway?",
]


def coverage_panel(R):
    """What the searched corpus contains, by year and kind, so its age and size are visible."""
    df = pd.DataFrame(copilot.corpus_summary(R.chunks))
    year = df["year"].dropna()
    a, b, c, d = st.columns(4)
    a.metric("Documents searched", len(df))
    b.metric("Passages", int(df["chunks"].sum()))
    c.metric("Newest year", int(year.max()) if len(year) else "n/a")
    d.metric("From 2016 on", f"{(year >= 2016).mean():.0%}" if len(year) else "n/a")
    chart = df.assign(year=df["year"].map(lambda y: str(int(y)) if pd.notna(y) else "no date")).groupby(["year", "kind"], as_index=False).size()
    plot(px.bar(chart, x="year", y="size", color="kind", labels=dict(size="documents")))
    st.caption("Many incident reports are old, and the corpus holds no document that states transfer or lifting limits as numbers. "
               "Use the filters below to prefer recent guidance. Dates are the publication dates recorded when the page was collected.")


def assistant_tab():
    """Question answering over the corpus with filters, cited sources and an honest no-answer."""
    st.subheader("Safety Assistant")
    st.caption("Ask a question about offshore operations. The answer is built from the HSE, MAIB and other guidance documents, with the sources listed.")
    scope = st.radio("Search scope", ["Offshore-focused documents", "All documents"], horizontal=True, key="qa_scope")
    m1, m2 = st.columns(2)
    choice = m1.selectbox("Search method", list(METHOD_CHOICES), key="qa_method")
    wanted = METHOD_CHOICES[choice] or copilot.best_method()
    count = m2.selectbox("Sources to show", ["Auto", 3, 4, 5, 6, 8], key="qa_sources")
    R, available = load_search(scope == "All documents", wanted != "bm25")
    method = wanted if wanted in available else "bm25"
    if method != wanted:
        st.warning(f"{wanted} search is not available in this deployment because the embedding model is not installed. Using keyword search.")
    with st.expander("What the corpus covers"):
        coverage_panel(R)
    c1, c2 = st.columns(2)
    kinds = c1.multiselect("Document types", ["Guidance and notices", "Incident reports"], default=["Guidance and notices", "Incident reports"], key="qa_kinds")
    years = sorted({y for y in (copilot.year_of(c.get("date")) for c in R.chunks) if y})
    min_year = None
    if years and years[0] < years[-1]:
        chosen = c2.slider("Only documents from this year on", years[0], years[-1], years[0], key="qa_year")
        min_year = chosen if chosen > years[0] else None
    keep_undated = st.checkbox("Include documents with no recorded date", value=True, key="qa_undated")
    allowed = copilot.filter_mask(R.chunks, kinds or None, min_year, keep_undated)
    docs_match = len({c["doc_id"] for c, ok in zip(R.chunks, allowed) if ok})
    st.caption(f"{docs_match} documents match the filters.")
    typed = st.text_input("Your question", placeholder="For example: when should crew transfers be suspended in high waves?", key="qa_question")
    example = st.selectbox("Or pick an example", ["(none)"] + EXAMPLES, key="qa_example")
    question = typed.strip() or ("" if example == "(none)" else example)
    if not question:
        st.info("Type a question or pick an example. Answers come only from the documents in the corpus.")
        st.warning(DISCLAIMER)
        return
    k = copilot.default_sources(question) if count == "Auto" else int(count)
    res = answer.answer(R, question, method, k=k, llm=load_llm(), allowed=allowed, spread=k >= 5)
    _, calibrated = answer.threshold()
    st.caption(f"Method: {method}. Sources: {k}" + (" (several, because the question asks about past events)" if count == "Auto" and k > 3 else "") +
               ". The relevance check uses keyword overlap.")
    if res["status"] == "no_guidance":
        st.info(f"No guidance on this was found in the {docs_match} matching documents (best match score {res['score']:.1f}, needed {res['min_score']:.1f}). "
                "Try different words, widen the filters, or search all documents.")
        if res["passages"]:
            with st.expander("Closest passages anyway (low relevance)"):
                passage_cards(res["passages"])
    else:
        related = res["status"] == "related"
        if related:
            st.warning(f"No passage answers this directly (best match score {res['score']:.1f}, needed {res['min_score']:.1f}). "
                       "The closest related passages are shown as background. Read them in full and check the rules that apply to your site.")
        st.markdown("**Closest related passages**" if related else "**Answer**")
        st.write(res["text"])
        st.caption("Written by a language model from the sources below. Check it against the quoted sentences and the sources." if res["mode"] == "model"
                   else "Sentences copied from the sources below, each tagged with its source number. Nothing is added.")
        if res["mode"] == "model" and res["sentences"]:
            with st.expander("Key sentences from the sources, quoted exactly"):
                for sent in res["sentences"]:
                    st.markdown(f"- {sent['text']} [{sent['source']}]")
        if not calibrated and not related:
            st.caption("The relevance threshold is the default, not yet calibrated on the benchmark.")
        st.markdown("**Sources**")
        passage_cards(res["passages"])
    st.warning(DISCLAIMER)


def replay_mode():
    """Replay held-out 2026 hours."""
    model, scaler, features, medians, _ = load_model()
    sample = load_sample()
    st.caption("Replay of held-out 2026 hours the model never saw in training or tuning.")
    c1, c2 = st.columns(2)
    site = c1.selectbox("Site", sorted(sample["site"].unique()), key="replay_site")
    names = ["All"] + copilot.CLASS_NAMES
    truth = c2.selectbox("Show only moments where the observed worst class was", names, key="replay_truth")
    pool = sample[sample["site"] == site]
    if truth != "All":
        pool = pool[pool["y"] == names.index(truth) - 1]
    if pool.empty:
        st.info("No moments match this choice at this site. Try another class or site.")
        return
    stamps = pool["time"].sort_values().dt.strftime("%Y-%m-%d %H:%M").tolist()
    when = st.selectbox("Moment", stamps, key="replay_moment")
    row = pool[pool["time"] == pd.Timestamp(when)].iloc[0]
    proba = model.predict_proba(scaler.transform(pd.DataFrame([row[features].astype(float)], columns=features)))[0]
    pred = int(np.argmax(proba))
    label = copilot.CLASS_NAMES[pred]
    risk_badge(label, float(proba[pred]))
    left, right = st.columns(2)
    with left:
        st.markdown("**Class probabilities**")
        plot(class_bars(proba))
        st.markdown(f"Observed worst class over the next 6 hours: **{copilot.CLASS_NAMES[int(row['y'])]}**. "
                    f"A no-model baseline that only reads the current conditions says **{copilot.CLASS_NAMES[int(row['y_persist'])]}**.")
    with right:
        st.markdown("**Conditions at that hour**")
        conditions_panel(row)
    drivers = explain.top_drivers(model, scaler, features, medians, row, pred)
    st.markdown(f"**What pushed the forecast towards {label}**")
    plot(drivers_chart(drivers))


def live_mode():
    """Live conditions for every site, the model's call and the weather model's own six-hour outlook."""
    model, scaler, features, medians, res = load_model()
    sample = load_sample()
    if st.button("Refresh live data", key="live_refresh"):
        load_live.clear()
    try:
        df = load_live()
        th = cfg.THRESHOLD_SETS[cfg.ACTIVE_THRESHOLDS]
        tbl, rows, now = live.assess(df, model, scaler, features, res.get("feature_set", "base"), medians, th,
                                       positions=live.site_positions(sample))
    except live.LiveDataError as exc:
        st.error(f"Live data is not available right now ({exc}). Switch to the replay mode to use the copilot on held-out hours.")
        return
    st.caption(f"Conditions at {now:%Y-%m-%d %H:%M} UTC from Open-Meteo weather and wave models. The model was trained on reanalysis data. "
               f"{shift_note()} The model forecasts the worst class over the next 6 hours.")
    show = tbl.assign(model=tbl["model_class"].map(dict(enumerate(copilot.CLASS_NAMES))),
                        weather_forecast=tbl["forecast_class"].map(dict(enumerate(copilot.CLASS_NAMES))))
    table_view = show[["site", "model", "p_critical", "weather_forecast", "wind_speed_100m", "wind_gusts_10m", "wave_height"]].round(2)
    table(table_view.rename(columns={"p_critical": "P(Critical)", "wind_speed_100m": "wind 100m m/s", "wind_gusts_10m": "gusts m/s", "wave_height": "waves m"}))
    order = tbl.sort_values(["model_class", "p_critical"], ascending=False)["site"].tolist()
    site = st.selectbox("Site", order, key="live_site")
    r = tbl[tbl["site"] == site].iloc[0]
    pred = int(r["model_class"])
    proba = np.array([r["p_normal"], r["p_warning"], r["p_critical"]])
    risk_badge(copilot.CLASS_NAMES[pred], float(proba[pred]))
    fc = r["forecast_class"]
    if pd.notna(fc):
        agree = int(fc) == pred
        st.markdown(f"The weather model's own forecast for the next 6 hours crosses the limits for **{copilot.CLASS_NAMES[int(fc)]}**. "
                    + ("It agrees with the model." if agree else "It differs from the model, so check both before acting."))
    left, right = st.columns(2)
    with left:
        st.markdown("**Class probabilities**")
        plot(class_bars(proba))
    with right:
        st.markdown("**Current conditions**")
        conditions_panel(rows.loc[site])
    plot(forecast_figure(df[df["site"] == site], now))
    drivers = explain.top_drivers(model, scaler, features, medians, rows.loc[site], pred)
    st.markdown(f"**What pushed the forecast towards {copilot.CLASS_NAMES[pred]}**")
    plot(drivers_chart(drivers))


def eda_tab():
    """Data tab: summaries built by build_eda_summary.py."""
    facts = read_json(cfg.EDA_DIR / "eda_facts.json")
    if not facts:
        st.info("Run `python src/build_eda_summary.py` and commit data/processed/eda to show this tab.")
        return
    a, b, c, d = st.columns(4)
    a.metric("Hourly rows", f"{facts['rows']:,}")
    b.metric("Sites", len(facts["sites"]))
    c.metric("Period", f"{facts['first_hour'][:4]} to {facts['last_hour'][:4]}")
    d.metric("Safety documents", f"{facts.get('documents', 0):,}")
    st.caption("Weather from Open-Meteo (ERA5 reanalysis, ERA5-Ocean waves). Safety text from MAIB and HSE public pages.")

    monthly = read_csv(cfg.EDA_DIR / "eda_monthly.csv")
    if monthly is not None:
        st.subheader("Seasonal pattern by site")
        metric = st.selectbox("Measure", ["wind_mean", "wave_mean", "wave_p95", "gust_p95"], index=2)
        plot(px.line(monthly, x="month", y=metric, color="site", markers=True))
    share = read_csv(cfg.EDA_DIR / "eda_class_share.csv")
    if share is not None:
        st.subheader("Class balance")
        site = st.selectbox("Site", ["All sites"] + sorted(share["site"].unique()))
        s = share if site == "All sites" else share[share["site"] == site]
        s = s.groupby(["year", "class"], as_index=False)["hours"].sum()
        s["share"] = s["hours"] / s.groupby("year")["hours"].transform("sum")
        fig = px.bar(s, x="year", y="share", color="class", color_discrete_map=COLOURS, category_orders={"class": copilot.CLASS_NAMES})
        plot(fig)
    corr = read_csv(cfg.EDA_DIR / "eda_corr.csv", index_col=0)
    if corr is not None:
        st.subheader("Wave height correlation between sites")
        plot(px.imshow(corr, zmin=0.5, zmax=1, color_continuous_scale="Blues", text_auto=".2f"))
        st.caption("High correlation means the sites are not independent, so results across sites should not be read as separate trials.")
    corpus = read_csv(cfg.EDA_DIR / "eda_corpus.csv")
    if corpus is not None:
        st.subheader("Safety corpus")
        table(corpus)
        st.caption(f"{facts.get('core_documents', 0)} documents ({facts.get('core_chunks', 0):,} chunks) form the offshore-focused core that the copilot searches.")


def percent(x):
    """Format a fraction as a three decimal number."""
    return f"{x:.3f}"


def benchmark_tab():
    """Model and retrieval evidence, with the written justification and limitations."""
    _, _, _, _, res = load_model()
    st.subheader("Forecast model comparison")
    rows = [dict(model=n, validation_macro_F1=r["val_macro_f1"], test_macro_F1=r["test_macro_f1"], test_critical_recall=r["test_crit_recall"],
                 latency_ms=r.get("latency_ms"), size_mb=r.get("size_mb")) for n, r in res["models"].items()]
    table(pd.DataFrame(rows).round(3))
    st.caption(f"Winner: {res['winner']} ({res.get('feature_set', 'base')} features). Chosen on the validation year only, then scored once on 2026. "
               f"Rule: {res['selection_rule']}")

    cm = np.array(res["models"][res["winner"]]["cm_test"])
    fig = px.imshow(cm, x=copilot.CLASS_NAMES, y=copilot.CLASS_NAMES, text_auto=True, color_continuous_scale="Blues",
                    labels=dict(x="Predicted", y="Observed"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion matrix, 2026 test year**")
        plot(fig)
    with right:
        st.markdown("**Critical recall by month, model vs baseline**")
        m = pd.DataFrame(res["errors"]["by_month"]).T.rename_axis("month").reset_index()
        m = m[m["critical_hours"] > 0].melt("month", ["model_crit_recall", "persist_crit_recall"], "series", "recall")
        plot(px.bar(m, x="month", y="recall", color="series", barmode="group"))
    st.markdown("**Results by site (2026)**")
    site = pd.DataFrame(res["errors"]["by_site"]).T.rename_axis("site").reset_index()
    table(site.round(3))

    boot = read_json(cfg.MODELS_DIR / "bootstrap_test.json")
    if boot:
        st.markdown("**Uncertainty (day-block bootstrap, 95% intervals, test year)**")
        b = pd.DataFrame([dict(model=n, macro_F1=f"{v['macro_f1']:.3f} [{v['macro_f1_ci'][0]:.3f}, {v['macro_f1_ci'][1]:.3f}]",
                               critical_recall=f"{v['crit_recall']:.3f} [{v['crit_recall_ci'][0]:.3f}, {v['crit_recall_ci'][1]:.3f}]")
                          for n, v in boot["models"].items()])
        table(b)

    st.subheader("Retrieval comparison")
    ret = read_json(cfg.RETRIEVAL_RESULTS_PATH)
    if ret:
        r = pd.DataFrame(ret["methods"]).T.rename_axis("method").reset_index()
        table(r.round(3))
        st.caption(f"{ret['queries_scored']} queries scored against pooled relevance marks. Small, self-made benchmark: read differences with care.")
        if "by_complexity" in ret:
            rows = [dict(complexity=g, method=m, **v) for g, d in ret["by_complexity"].items() for m, v in d.items()]
            table(pd.DataFrame(rows).round(3))
    else:
        st.info("Retrieval results appear here after the benchmark is run.")

    st.subheader("Why this design")
    st.write("The forecast uses boosted trees because they scored highest on the validation year while meeting the size and speed limits, "
             "and they beat a persistence baseline that assumes the next six hours look like now. Safety passages come from keyword (BM25) search, which scored best on our retrieval benchmark.")
    st.subheader("Limits")
    st.write("Limits are assumed operating thresholds from public sources, not any operator's own. Inputs are reanalysis values, not live forecasts or "
             "observations. The model predicts threshold crossings, not accidents. Warning is the weakest class, and most missed Critical hours are "
             "predicted as Warning. The eight sites are correlated. The corpus is mostly incident reports, and no document states transfer limits. "
             "The retrieval benchmark is small and self-made.")


def main():
    """Page layout."""
    st.title("North Sea Offshore Operations Risk & Safety Copilot")
    st.caption("Six-hour hazard forecast for eight North Sea sites, with cited UK HSE, MAIB and industry guidance.")
    needed = [cfg.MODELS_DIR / "best_model.joblib", cfg.MODELS_DIR / "results.json", cfg.TEST_SAMPLE_PATH, cfg.CHUNKS_PATH]
    missing = [str(p.relative_to(cfg.ROOT)) for p in needed if not p.exists()]
    if missing:
        st.error("Missing files: " + ", ".join(missing))
        st.stop()
    load_model()
    t1, t2, t3, t4, t5 = st.tabs(["Live Forecast", "Safety Assistant", "Replay (to 10 Nov 2026)", "Data & EDA", "Model Benchmarks"])
    with t1:
        live_mode()
    with t2:
        assistant_tab()
    with t3:
        replay_mode()
    with t4:
        eda_tab()
    with t5:
        benchmark_tab()


main()
