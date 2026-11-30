"""Offline tests of question answering, the no-guidance guard and calibration."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import answer
import calibrate_answer_threshold as cal
import config as cfg
import copilot
import retrieval as rt
from test_retrieval import fake_encode

DOCS = {
    "d1": "Crew transfer by vessel should be suspended when significant wave height exceeds the limit set in the transfer plan. "
          "The vessel master and the offshore installation manager must agree before any gangway transfer starts. Fenders must be inspected.",
    "d2": "Lifting operations with the platform crane must stop when wind speed passes the limit in the crane manual. "
          "The crane operator and the banksman agree the limit before the lift. Dropped objects are the main hazard in wind.",
    "d3": "Helicopter landings on the helideck require a clear deck and reported gusts below the operator limit for the aircraft type. "
          "Flight crew check the wind before landing on the platform helideck.",
    "d4": "Fishing vessel stability depends on the freeboard and the loading of the catch on deck when trawling in poor weather conditions.",
    "d5": "Diving operations from a support vessel need a surface supply plan, a bell and a standby diver in every case under the rules.",
    "d6": "Mooring lines must be inspected for wear before a tanker approaches the loading buoy at the terminal in any sea condition.",
}


def retriever():
    chunks = [dict(chunk_id=f"{d}-0", doc_id=d, title=f"Title {d}", url=f"https://x/{d}", source="HSE", core=True, text=t) for d, t in DOCS.items()]
    return rt.Retrievers(chunks, fake_encode([c["text"] for c in chunks]), fake_encode)


def test_split_sentences_filters_debris():
    s = answer.split_sentences("Short. " + DOCS["d1"] + " 1234 5678 9012 3456 7890 1234 5678 9012 3456 7890 1234")
    assert all(len(x) >= 40 for x in s) and len(s) == 2


def test_answer_cites_sources_and_picks_best_sentence():
    R = retriever()
    res = answer.answer(R, "when to stop crew transfer in high waves", "bm25", min_score=0.5)
    assert res["status"] == "answered" and res["mode"] == "extractive"
    assert res["passages"][0]["doc_id"] == "d1" and "[1]" in res["text"]
    assert any("wave height" in s["text"] for s in res["sentences"])


def test_no_guidance_below_threshold():
    R = retriever()
    res = answer.answer(R, "pension rules for retired teachers", "bm25", min_score=3.0)
    assert res["status"] == "no_guidance" and res["text"] == ""


def test_llm_used_only_when_grounded():
    R = retriever()
    good = lambda q, p: "Stop the transfer above the wave limit [1]."
    bad = lambda q, p: "Stop the transfer above 2 metres."
    wrong = lambda q, p: "Stop the transfer [9]."
    boom = lambda q, p: 1 / 0
    q = "when to stop crew transfer in high waves"
    assert answer.answer(R, q, "bm25", min_score=0.5, llm=good)["mode"] == "model"
    for f in (bad, wrong, boom):
        assert answer.answer(R, q, "bm25", min_score=0.5, llm=f)["mode"] == "extractive"


def test_make_llm_with_fake_client():
    class Block:
        type = "text"
        text = "Answer [1]."

    class Client:
        class messages:
            @staticmethod
            def create(**kw):
                assert "Passages:" in kw["messages"][0]["content"] and kw["system"]
                return type("M", (), {"content": [Block()]})()

    run = answer.make_llm(None, client=Client())
    assert run("q", [dict(title="T", text="some text")]) == "Answer [1]."
    assert answer.make_llm(None) is None


def test_threshold_file(tmp_path):
    assert answer.threshold(tmp_path / "none.json") == (cfg.ANSWER_MIN_SCORE, False)
    p = tmp_path / "t.json"
    p.write_text('{"min_score": 4.2}')
    assert answer.threshold(p) == (4.2, True)


def test_calibration_separates_groups():
    R = retriever()
    queries = pd.DataFrame(dict(qid=["Q1", "Q2", "Q3", "Q4"], query=["crew transfer wave height limit", "crane lifting wind limit",
                                                                       "pension rules retired teachers", "football league fixtures"]))
    pool = pd.DataFrame(dict(qid=["Q1", "Q2", "Q3", "Q4"], relevant=[1, 1, 0, 0]))
    res = cal.calibrate(R, queries, pool)
    assert res["balanced_accuracy"] == 1.0 and res["answerable"] == 2 and res["min_score"] > 0


def test_excerpt_when_no_sentence_qualifies():
    chunks = [dict(chunk_id="a-0", doc_id="a", title="A", url="u", source="HSE", core=True, text="crew transfer wave height limit " * 30),
              dict(chunk_id="b-0", doc_id="b", title="B", url="v", source="HSE", core=True, text="helicopter helideck gusts landing " * 30),
              dict(chunk_id="c-0", doc_id="c", title="C", url="w", source="HSE", core=True, text="diving bell surface supply standby " * 30)]
    R = rt.Retrievers(chunks, fake_encode([c["text"] for c in chunks]), fake_encode)
    res = answer.answer(R, "crew transfer wave height", "bm25", min_score=0.1)
    assert res["status"] == "answered" and res["text"].endswith("[1]") and "crew transfer" in res["text"]


def test_spread_takes_one_sentence_per_source():
    R = retriever()
    res = answer.answer(R, "limit when wind and waves are high for crew transfer crane helicopter", "bm25", k=3, min_score=0.1, spread=True)
    sources = [s["source"] for s in res["sentences"]]
    assert len(sources) == len(set(sources)) and len(sources) >= 2
    assert all(f"[{n}]" in res["text"] for n in sources)


class FakeChatSession:
    def __init__(self, text="Stop the transfer above the wave limit [1].", status=200):
        self.text, self.status, self.calls = text, status, []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append((url, headers, json))
        outer = self
        return type("R", (), {"status_code": self.status, "json": lambda self: {"choices": [{"message": {"content": outer.text}}]}})()


def test_chat_llm_request_and_grounding():
    sess = FakeChatSession()
    run = answer.make_chat_llm("key123", "https://example.test/v1/", "some-model", session=sess)
    assert run("q", [dict(title="T", text="some text")]) == "Stop the transfer above the wave limit [1]."
    url, headers, body = sess.calls[0]
    assert url == "https://example.test/v1/chat/completions" and headers["Authorization"] == "Bearer key123"
    assert body["model"] == "some-model" and body["messages"][0]["role"] == "system" and "Passages:" in body["messages"][1]["content"]
    assert answer.make_chat_llm("") is None
    R = retriever()
    q = "when to stop crew transfer in high waves"
    assert answer.answer(R, q, "bm25", min_score=0.5, llm=run)["mode"] == "model"
    failing = answer.make_chat_llm("k", session=FakeChatSession(status=429))
    assert answer.answer(R, q, "bm25", min_score=0.5, llm=failing)["mode"] == "extractive"


def test_llm_from_settings_priority(monkeypatch):
    import types

    fake = types.ModuleType("anthropic")
    fake.Anthropic = lambda api_key=None: object()
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    assert answer.llm_from_settings(lambda n: "") is None
    assert answer.llm_from_settings(lambda n: {"LLM_API_KEY": "k"}.get(n, "")) is not None
    assert answer.llm_from_settings(lambda n: {"ANTHROPIC_API_KEY": "k", "LLM_API_KEY": "j"}.get(n, "")) is not None


def test_timeout_setting_is_passed_on():
    seen = {}

    class S:
        def post(self, url, headers=None, json=None, timeout=None):
            seen["timeout"] = timeout
            return type("R", (), {"status_code": 200, "json": lambda self: {"choices": [{"message": {"content": "x [1]"}}]}})()

    answer.make_chat_llm("k", session=S(), timeout=150)("q", [dict(title="T", text="t")])
    assert seen["timeout"] == 150
    answer.make_chat_llm("k", session=S())("q", [dict(title="T", text="t")])
    assert seen["timeout"] == cfg.LLM_TIMEOUT_S
    assert answer.llm_from_settings(lambda n: {"LLM_API_KEY": "k", "LLM_TIMEOUT": "120"}.get(n, "")) is not None


def test_related_when_score_low_but_topic_words_match():
    R = retriever()
    res = answer.answer(R, "when to stop crew transfer in high waves", "bm25", min_score=1000.0)
    assert res["status"] == "related" and res["passages"] and "[1]" in res["text"]
    assert res["mode"] == "extractive"


def test_related_never_calls_the_model():
    R = retriever()
    calls = []
    res = answer.answer(R, "when to stop crew transfer in high waves", "bm25", min_score=1000.0, llm=lambda q, p: calls.append(1) or "x [1]")
    assert res["status"] == "related" and not calls


def test_off_topic_question_has_no_guidance_even_with_common_words():
    R = retriever()
    res = answer.answer(R, "what is the best pizza topping", "bm25", min_score=1000.0)
    assert res["status"] == "no_guidance" and res["text"] == ""


def test_coverage_folds_plurals_and_ignores_question_words():
    hits, share = answer.coverage("when should crew transfers stop", [dict(text="The crew transfer must stop above the limit.")])
    assert hits == 3 and share == 1.0


def test_related_gives_one_sentence_per_source_in_rank_order():
    R = retriever()
    res = answer.answer(R, "when to stop crew transfer in high waves", "bm25", k=2, min_score=1000.0)
    assert res["status"] == "related"
    assert [s["source"] for s in res["sentences"]] == sorted({s["source"] for s in res["sentences"]})
    assert len({s["source"] for s in res["sentences"]}) == len(res["sentences"])


def test_run_on_table_text_is_cut_into_excerpts_that_keep_numbers():
    text = ("Capability matrix " * 10 + "Poor prevailing conditions = Average Wave Height >1.5 m/Sea State >3/Wind speed >10kts "
            "Capability sub capabilities " * 6)
    parts = answer.split_sentences(text)
    assert len(parts) > 1 and all(len(p) < 340 for p in parts)
    assert any("Average Wave Height >1.5 m" in p for p in parts)
    assert all(p.startswith("... ") or p.startswith("Capability") for p in parts)
