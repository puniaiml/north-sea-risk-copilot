"""Offline tests of the app helpers, the EDA summaries and a headless run of the Streamlit app."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import build_eda_summary as eda
import config as cfg
import copilot
import retrieval as rt
import live
import train_models as tm
from test_labels import synthetic
from test_live import FakeSession
from test_retrieval import TEXTS, fake_encode


def write_chunks(path):
    kinds = {"d1": ("HSE", "hse_notice", "2024-03-01"), "d2": ("MAIB", "maib_report", "2008-05-01"),
             "d3": ("HSE", "hse_bulletin", "2019-01-01"), "d4": ("MAIB", "maib_report", "")}
    chunks = [dict(chunk_id=f"{d}-0", doc_id=d, title=f"Title {d}", url=f"https://x/{d}", source=kinds[d][0], doc_type=kinds[d][1],
                   date=kinds[d][2], core=d != "d4", text=(t.capitalize() + " as set out in the plan for the work. ") * 4) for d, t in TEXTS.items()]
    with open(path, "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    return chunks


def test_filter_mask_and_summary():
    chunks = [dict(doc_id="a", doc_type="hse_notice", date="2024-03-01", source="HSE"),
              dict(doc_id="b", doc_type="maib_report", date="2008-05-01", source="MAIB"),
              dict(doc_id="b", doc_type="maib_report", date="2008-05-01", source="MAIB"),
              dict(doc_id="c", doc_type="maib_report", date="", source="MAIB")]
    assert copilot.filter_mask(chunks).tolist() == [True] * 4
    assert copilot.filter_mask(chunks, kinds=["Guidance and notices"]).tolist() == [True, False, False, False]
    assert copilot.filter_mask(chunks, min_year=2016).tolist() == [True, False, False, True]
    assert copilot.filter_mask(chunks, min_year=2016, keep_undated=False).tolist() == [True, False, False, False]
    summary = copilot.corpus_summary(chunks)
    assert len(summary) == 3 and sum(d["chunks"] for d in summary) == 4
    assert copilot.year_of("2019-01-01") == 2019 and copilot.year_of("") is None and copilot.year_of("n/a") is None


def test_incident_questions_get_more_sources():
    assert copilot.is_incident_question("Have there been any previous offshore accidents involving crane lifting in high wind?")
    assert copilot.default_sources("Have there been any previous offshore accidents involving crane lifting in high wind?") == 6
    assert not copilot.is_incident_question("When should crew transfers be suspended in high waves?")
    assert copilot.default_sources("When should crew transfers be suspended in high waves?") == 3


def test_query_and_method(tmp_path):
    q = copilot.build_query(2, ["wave_height_max_6h", "wind_gusts_10m", "wave_delta_1h"], "crew transfer at 14:00")
    assert "wave height" in q and "wind gusts" in q and q.endswith("crew transfer at 14:00")
    assert copilot.best_method(tmp_path / "none.json") == "hybrid"
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"methods": {"bm25": {"mrr": 0.5}, "dense": {"mrr": 0.4}, "hybrid": {"mrr": 0.45}}}))
    assert copilot.best_method(p) == "bm25"


def test_core_retriever_modes():
    import tempfile
    chunks = write_chunks(Path(tempfile.mkdtemp()) / "c.jsonl")
    emb = fake_encode([c["text"] for c in chunks])
    R, avail = copilot.core_retriever(chunks, emb, fake_encode)
    assert avail == rt.METHODS and len(R.chunks) == 3
    R2, avail2 = copilot.core_retriever(chunks, None, None)
    assert avail2 == ["bm25"]
    assert R2.top_chunks("bm25", "helicopter helideck gusts", k=1)[0]["doc_id"] == "d3"


def test_eda_summary(tmp_path):
    cpath = tmp_path / "chunks.jsonl"
    write_chunks(cpath)
    facts = eda.build(synthetic(), cpath, tmp_path / "eda")
    assert facts["rows"] > 0 and facts["core_documents"] == 3 and facts["chunks"] == 4
    for name in ("eda_monthly.csv", "eda_class_share.csv", "eda_corr.csv", "eda_corpus.csv", "eda_facts.json"):
        assert (tmp_path / "eda" / name).exists()
    share = pd.read_csv(tmp_path / "eda" / "eda_class_share.csv")
    assert set(share["class"]) <= {"Normal", "Warning", "Critical"}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    df = synthetic()
    mdir = tmp_path / "models"
    sample = tmp_path / "test_sample.csv"
    monkeypatch.setattr(cfg, "MODELS_DIR", mdir)
    monkeypatch.setattr(cfg, "TEST_SAMPLE_PATH", sample)
    tm.run(df, "cited", quick=True)
    chunks_path = tmp_path / "chunks.jsonl"
    chunks = write_chunks(chunks_path)
    np.save(tmp_path / "emb.npy", fake_encode([c["text"] for c in chunks]))
    monkeypatch.setattr(cfg, "CHUNKS_PATH", chunks_path)
    monkeypatch.setattr(cfg, "EMBEDDINGS_PATH", tmp_path / "emb.npy")
    monkeypatch.setattr(cfg, "EDA_DIR", tmp_path / "eda")
    monkeypatch.setattr(cfg, "RETRIEVAL_RESULTS_PATH", tmp_path / "ret.json")
    monkeypatch.setattr(cfg, "ANSWER_THRESHOLD_PATH", tmp_path / "threshold.json")
    (tmp_path / "threshold.json").write_text('{"min_score": 0.5}')
    monkeypatch.setattr(rt, "load_encoder", lambda: fake_encode)
    sess = FakeSession(None)
    real = live.fetch_all
    monkeypatch.setattr(live, "fetch_all", lambda sites=None, session=None, pause=0: real({"A": (55.0, 1.0), "B": (56.0, 2.0)}, session=sess, pause=0))
    monkeypatch.setattr(live, "current_hour", lambda now=None: pd.Timestamp("2026-11-21 12:00"))
    eda.build(df, chunks_path, tmp_path / "eda")
    (tmp_path / "ret.json").write_text(json.dumps({
        "queries_scored": 5, "methods": {m: dict(hit_at_3=0.9, recall_at_3=0.8, mrr=0.7 + i / 100, mean_query_ms=5.0, queries=5)
                                         for i, m in enumerate(rt.METHODS)},
        "by_complexity": {"simple": {m: dict(hit_at_3=0.9, recall_at_3=0.8, mrr=0.7, mean_query_ms=5.0, queries=3) for m in rt.METHODS}}}))
    return tmp_path


def fresh_app():
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    st.cache_resource.clear()
    st.cache_data.clear()
    return AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()


def test_app_has_five_tabs_and_live_view(workspace):
    at = fresh_app()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 5
    assert any("Conditions at 2026-11-21 12:00 UTC" in c.value for c in at.caption)
    at.selectbox(key="live_site").select(at.selectbox(key="live_site").options[-1]).run()
    assert not at.exception, [e.value for e in at.exception]


def test_replay_tab_still_works(workspace):
    at = fresh_app()
    sites = at.selectbox(key="replay_site").options
    at.selectbox(key="replay_site").select(sites[-1]).run()
    assert not at.exception, [e.value for e in at.exception]
    at.selectbox(key="replay_truth").select("Critical").run()
    assert not at.exception, [e.value for e in at.exception]


def test_assistant_answers_cites_and_refuses(workspace):
    at = fresh_app()
    at.text_input(key="qa_question").input("crew transfer wave height limit").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(m.value.startswith("**Answer**") for m in at.markdown)
    assert any(c.value.startswith("Method:") for c in at.caption)
    at.text_input(key="qa_question").input("pension rules for retired teachers xyz").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("No guidance on this was found" in i.value for i in at.info)


def test_assistant_filters_and_scope(workspace):
    at = fresh_app()
    at.multiselect(key="qa_kinds").set_value(["Guidance and notices"]).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("documents match the filters" in c.value for c in at.caption)
    at.slider(key="qa_year").set_value(2020).run()
    assert not at.exception, [e.value for e in at.exception]
    at.radio(key="qa_scope").set_value("All documents").run()
    assert not at.exception, [e.value for e in at.exception]


def test_app_with_keyword_method_skips_embedding_model(workspace, monkeypatch):
    (workspace / "ret.json").write_text(json.dumps({
        "queries_scored": 5, "methods": {"bm25": dict(hit_at_3=1, recall_at_3=1, mrr=0.9, mean_query_ms=5.0, queries=5),
                                         "dense": dict(hit_at_3=1, recall_at_3=1, mrr=0.5, mean_query_ms=5.0, queries=5)}}))

    def boom():
        raise AssertionError("encoder must not load")

    monkeypatch.setattr(rt, "load_encoder", boom)
    at = fresh_app()
    assert not at.exception, [e.value for e in at.exception]
    at.text_input(key="qa_question").input("crew transfer wave height limit").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Method: bm25" in c.value for c in at.caption)


def test_live_failure_is_reported(workspace, monkeypatch):
    def fail(*a, **k):
        raise live.LiveDataError("offline")

    monkeypatch.setattr(live, "fetch_all", fail)
    at = fresh_app()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Live data is not available" in e.value for e in at.error)


def test_assistant_method_selector_and_source_count(workspace):
    at = fresh_app()
    at.selectbox(key="qa_method").select("Hybrid (keyword + embedding)").run()
    at.selectbox(key="qa_sources").select(5).run()
    at.text_input(key="qa_question").input("crew transfer wave height limit").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Method: hybrid. Sources: 5" in c.value for c in at.caption)


def test_assistant_incident_question_uses_six_sources(workspace):
    at = fresh_app()
    at.text_input(key="qa_question").input("Have there been any previous accidents involving crane lifting in wind?").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Sources: 6" in c.value for c in at.caption)


def test_assistant_falls_back_when_embeddings_unavailable(workspace, monkeypatch):
    def boom():
        raise ImportError("no sentence_transformers")

    monkeypatch.setattr(rt, "load_encoder", boom)
    at = fresh_app()
    at.selectbox(key="qa_method").select("Embedding (dense)").run()
    at.text_input(key="qa_question").input("crew transfer wave height limit").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("not available in this deployment" in w.value for w in at.warning)
    assert any("Method: bm25" in c.value for c in at.caption)


def test_model_answer_shows_quoted_evidence(workspace, monkeypatch):
    import requests

    class Resp:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "Stop the transfer above the wave limit [1]."}}]}

    monkeypatch.setattr(requests, "post", lambda *a, **k: Resp())
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    at = fresh_app()
    at.text_input(key="qa_question").input("crew transfer wave height limit").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Written by a language model" in c.value for c in at.caption)
    assert any("Key sentences from the sources" in e.label for e in at.expander)
