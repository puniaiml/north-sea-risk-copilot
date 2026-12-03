import altair as alt
import pandas as pd
import streamlit as st

import answer
import app_core as core
import app_data
import copilot
import retrieval

METHODS = {"bm25": "BM25 keywords", "dense": "Dense (MiniLM)", "hybrid": "Hybrid"}
KINDS = ["Guidance and notices", "Incident reports"]
EXAMPLES = [
    "When should crew transfers be suspended in high waves?",
    "What are the hazards of lifting operations in strong wind?",
    "What checks are needed before a helicopter lands on a platform in strong gusts?",
    "What lessons come from incidents during personnel transfer by gangway?",
]


def use_suggestion():
    """Put the chosen suggestion in the search box."""
    if st.session_state.suggestion:
        st.session_state.query = st.session_state.suggestion


def source_cards(passages, terms):
    """Numbered source passages matching the [n] tags in the answer, each with publisher, year, type and link."""
    for i, c in enumerate(passages, start=1):
        text, cut_start, cut_end = core.trim_to_sentences(answer.clean(c["text"]))
        year = copilot.year_of(c.get("date"))
        with st.container(border=True):
            st.markdown(f"**[{i}] [{core.md_escape(core.tidy_title(c['title']))}](<{c['url']}>)** :material/open_in_new:")
            st.caption(f"{c['source']} · {core.doc_type_label(c['doc_type'])} · {year if year else 'date not recorded'}")
            st.markdown(f"“{core.preview(text, terms)}”")
            with st.expander("Show full passage"):
                st.markdown(core.format_passage(text, terms, cut_start=cut_start, cut_end=cut_end))


def coverage(R):
    """What the searched corpus contains, by year and kind, so its age and size are visible."""
    df = pd.DataFrame(copilot.corpus_summary(R.chunks))
    year = df["year"].dropna()
    a, b, c, d = st.columns(4)
    a.metric("Documents searched", len(df))
    b.metric("Passages", int(df["chunks"].sum()))
    c.metric("Newest year", int(year.max()) if len(year) else "n/a")
    d.metric("From 2016 on", f"{(year >= 2016).mean():.0%}" if len(year) else "n/a")
    chart = (df.assign(year=df["year"].map(lambda y: str(int(y)) if pd.notna(y) else "no date"))
             .groupby(["year", "kind"], as_index=False).size())
    st.altair_chart(alt.Chart(chart).mark_bar().encode(
        x=alt.X("year:N", title=None), y=alt.Y("size:Q", title="documents"),
        color=alt.Color("kind:N", title=None), tooltip=["year", "kind", "size"]).properties(height=220),
        alt="Documents in the searched corpus by year and kind")
    st.caption("Many incident reports are old, and the corpus holds no document that states transfer or lifting limits as numbers. "
               "Use the filters to prefer recent guidance.")


f = app_data.current()
pred, hazard = f["pred"], f["hazard"]
auto = f["query"] or ""

# Refill the search box when the forecast changes, but keep the user's edits otherwise.
if st.session_state.get("query_auto") != auto or "query" not in st.session_state:
    st.session_state.query_auto = auto
    st.session_state.query = auto

st.caption(f"{core.site_label(st.session_state.site)} · {core.time_label(f['row']['time'])}{' UTC · live' if app_data.is_live() else ''} · forecast "
           f"**{core.CLASS_NAMES[pred]}**" + (f", driven mainly by {'waves' if hazard == 'wave' else 'wind'}" if pred > 0 else ""))

if pred == 0:
    st.info("The forecast is Normal, so no guidance is suggested. You can still ask a question or try a suggestion below.",
            title="No hazard forecast", icon=":material/check_circle:")

dense = app_data.dense_available()
with st.container(horizontal=True, vertical_alignment="bottom"):
    st.text_input("Ask a question about offshore operations", key="query", icon=":material/search:",
                  placeholder="for example: when should crew transfers stop because of wave height?", width=560,
                  persist_state="session")
    if dense:
        st.segmented_control("Method", list(METHODS), key="method", default="bm25", required=True,
                             format_func=METHODS.get, persist_state="session")
    st.toggle("Offshore documents only", key="core_only", value=True, persist_state="session",
              help="Search only documents flagged as offshore operations, as in the retrieval benchmark.")
method = st.session_state.get("method", "bm25") if dense else "bm25"

query = (st.session_state.query or "").strip()
chips = core.suggestions(core.load_suggestions(), pred, hazard, f["both"])
# Highlight a chip only while its text is the current search.
st.session_state.suggestion = query if query in chips else None
if chips:
    st.pills("Try a related search", chips, key="suggestion", on_change=use_suggestion)
st.selectbox("Or pick an example question", ["(none)"] + EXAMPLES, key="example",
             on_change=lambda: st.session_state.update(query=st.session_state.example) if st.session_state.example != "(none)" else None)

R, available = app_data.search(not st.session_state.core_only, method != "bm25")
if method not in available:
    st.warning(f"{METHODS[method]} is not available in this deployment. Using keyword search.")
    method = "bm25"

with st.expander("Filters and corpus coverage"):
    c1, c2, c3 = st.columns(3)
    kinds = c1.multiselect("Document types", KINDS, default=KINDS, key="kinds")
    years = sorted({y for y in (copilot.year_of(c.get("date")) for c in R.chunks) if y})
    min_year = None
    if years and years[0] < years[-1]:
        chosen = c2.slider("Only documents from this year on", years[0], years[-1], years[0], key="min_year")
        min_year = chosen if chosen > years[0] else None
    count = c3.selectbox("Sources to show", ["Auto", 3, 4, 5, 6, 8], key="n_sources")
    keep_undated = st.checkbox("Include documents with no recorded date", value=True, key="undated")
    coverage(R)

allowed = copilot.filter_mask(R.chunks, kinds or None, min_year, keep_undated)
docs_match = len({c["doc_id"] for c, ok in zip(R.chunks, allowed) if ok})
if not query:
    st.info("Type a question or pick a suggestion. Answers come only from the documents in the corpus.")
    st.stop()

k = copilot.default_sources(query) if count == "Auto" else int(count)
res = answer.answer(R, query, method, k=k, allowed=allowed, spread=k >= 5)
terms = set(retrieval.tokenize(query))

if res["status"] == "no_guidance":
    st.info(f"No guidance on this was found in the {docs_match} matching documents (best match score {res['score']:.1f}, "
            f"needed {res['min_score']:.1f}). Try different words, widen the filters, or turn off the offshore-only switch.",
            title="No guidance found", icon=":material/search_off:")
    if res["passages"]:
        with st.expander("Closest passages anyway (low relevance)"):
            source_cards(res["passages"], terms)
    st.stop()

related = res["status"] == "related"
if related:
    st.warning(f"No passage answers this directly (best match score {res['score']:.1f}, needed {res['min_score']:.1f}). "
               "The closest related passages are shown as background. Read them in full and check the rules that apply to your site.",
               title="Related guidance only", icon=":material/info:")
st.subheader("Closest related passages" if related else "Answer", anchor=False)
if res["sentences"]:
    for sent in res["sentences"]:
        st.markdown(f"{sent['text']} **[{sent['source']}]**")
else:
    st.write(res["text"])
st.caption("Sentences copied from the sources below, each tagged with its source number. Nothing is added.")
st.subheader("Sources", anchor=False)
source_cards(res["passages"], terms)
st.caption(f"{METHODS[method]} · {k} sources · {docs_match} documents match the filters. Words from your question are in bold. "
           "Read the full source before acting on it. Prototype for coursework, not for operational decisions.")
