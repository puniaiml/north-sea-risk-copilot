"""Answer a safety question from the retrieved passages, with citations and an honest "nothing found".

Retrieval returns the best passage of each of the top documents. The default answer is extractive: the
sentences of those passages that best match the question, each tagged with its source number. Nothing is
written that is not in a source. If a language model is configured, it writes a short grounded answer from
the same passages, and the result is used only when it cites at least one real source. When the best BM25 score
is below the calibrated threshold but the closest passages still share most of the question's topic words, the
status is "related": the passages are shown as background, not as an answer. With neither, the system says it
found no guidance.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import retrieval

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")
CITE_RE = re.compile(r"\[(\d+)\]")
QUESTION_WORDS = frozenset(
    "what when where which who whom whose why how should would could can may might must shall will does did do done "
    "about because than then there their they them this these those into over under also any all some such not "
    "best good need needs get give tell show use used using".split())
SYSTEM_PROMPT = (
    "You answer questions for offshore wind and oil and gas supervisors using only the numbered passages provided. "
    "Cite the passages you use as [1], [2]. If the passages do not answer the question, say that they do not. "
    "Never state limits, numbers or procedures that are not in the passages. Use plain words and at most 120 words."
)


def clean(text):
    """Remove decoding debris and collapse whitespace."""
    return re.sub(r"\s+", " ", text.replace("Â", " ")).strip()


def windows(text, size=260, step=130):
    """Overlapping word-boundary excerpts of a run-on text, marked with ellipses. Tables and matrices extracted from
    PDFs often have no sentence ends, so their key lines would otherwise be dropped."""
    words, out, start = text.split(), [], 0
    while start < len(words):
        end, length = start, 0
        while end < len(words) and length + len(words[end]) + 1 <= size:
            length += len(words[end]) + 1
            end += 1
        out.append(("... " if start else "") + " ".join(words[start:end]) + (" ..." if end < len(words) else ""))
        if end >= len(words):
            break
        start += max(1, len(" ".join(words[start:end]).split()) * step // size)
    return out


def split_sentences(text):
    """Sentences of reasonable length that are mostly words. Run-on text over 350 characters is cut into excerpts."""
    out = []
    for s in SENTENCE_RE.split(clean(text)):
        s = s.strip()
        letters = sum(ch.isalpha() for ch in s)
        if 40 <= len(s) <= 350 and letters / max(len(s), 1) > 0.7:
            out.append(s)
        elif len(s) > 350:
            out.extend(w for w in windows(s) if sum(ch.isalpha() for ch in w) / len(w) > 0.6)
    return out


def top_score(R, query, allowed=None):
    """Best BM25 chunk score for the query over the retriever's corpus, or over the allowed chunks only."""
    if not len(R.chunks):
        return 0.0
    scores = R.bm25.get_scores(retrieval.tokenize(query))
    if allowed is not None:
        scores = scores[np.asarray(allowed, dtype=bool)]
    return float(np.max(scores)) if len(scores) else 0.0


def stem(word):
    """Crude plural stripping so that transfers matches transfer."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def content_terms(text):
    """Distinct topic words of a text: no stop words, no question words, plurals folded."""
    return {stem(t) for t in retrieval.tokenize(text) if len(t) > 2 and t not in QUESTION_WORDS}


def coverage(query, passages):
    """Most query topic words found together in one passage, as (count, share of the query's topic words)."""
    terms = content_terms(query)
    if not terms or not passages:
        return 0, 0.0
    hits = max(len(terms & content_terms(p["text"])) for p in passages)
    return hits, hits / len(terms)


def threshold(path=None):
    """The calibrated minimum score if the calibration file exists, else the configured default."""
    path = Path(path or cfg.ANSWER_THRESHOLD_PATH)
    if path.exists():
        try:
            return float(json.load(open(path))["min_score"]), True
        except (KeyError, ValueError):
            pass
    return float(cfg.ANSWER_MIN_SCORE), False


def sentence_scores(query, pool):
    """Score each candidate by how many of the question's topic words it holds, shorter text first on ties.
    BM25 inside a pool of a few sentences gives zero or negative weights, so a plain count is steadier."""
    terms = content_terms(query)
    return np.array([len(terms & content_terms(x["text"])) - 0.0005 * len(x["text"]) for x in pool])


def best_sentences(query, passages, n=None):
    """The n sentences across the passages that best match the query, as dicts with their source number."""
    n = n or cfg.ANSWER_SENTENCES
    pool = [dict(source=i + 1, text=s, pos=j) for i, p in enumerate(passages) for j, s in enumerate(split_sentences(p["text"]))]
    if not pool:
        return []
    scores = sentence_scores(query, pool)
    keep = [pool[i] for i in np.argsort(-scores, kind="stable")[:n] if scores[i] >= 1]
    return sorted(keep, key=lambda x: (x["source"], x["pos"]))


def best_sentence_per_source(query, passages):
    """The single best matching sentence of each passage, in source order. Used when the question asks for several cases."""
    pool = [dict(source=i + 1, text=s, pos=j) for i, p in enumerate(passages) for j, s in enumerate(split_sentences(p["text"]))]
    if not pool:
        return []
    scores = sentence_scores(query, pool)
    best = {}
    for x, sc in zip(pool, scores):
        if sc >= 1 and (x["source"] not in best or sc > best[x["source"]][0]):
            best[x["source"]] = (sc, x)
    return [best[k][1] for k in sorted(best)]


def passage_block(passages):
    """The numbered passages as one text block for a prompt."""
    return "\n\n".join(f"[{i + 1}] {p['title']}\n{clean(p['text'])}" for i, p in enumerate(passages))


def make_llm(api_key, model=None, client=None):
    """Return fn(query, passages) -> text using the Anthropic API, or None without a key."""
    if not api_key and client is None:
        return None
    if client is None:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)

    def run(query, passages):
        msg = client.messages.create(model=model or cfg.LLM_MODEL, max_tokens=cfg.LLM_MAX_TOKENS, system=SYSTEM_PROMPT,
                                     messages=[dict(role="user", content=f"Passages:\n{passage_block(passages)}\n\nQuestion: {query}")])
        return "".join(b.text for b in msg.content if getattr(b, "type", "text") == "text").strip()

    return run


def make_chat_llm(api_key, base_url=None, model=None, session=None, timeout=None):
    """Return fn(query, passages) -> text for any OpenAI-compatible chat endpoint (Groq, OpenRouter and others), or None without a key."""
    if not api_key:
        return None
    session = session or requests
    url = (base_url or cfg.LLM_BASE_URL).rstrip("/") + "/chat/completions"

    def run(query, passages):
        body = dict(model=model or cfg.LLM_CHAT_MODEL, temperature=0, max_tokens=cfg.LLM_MAX_TOKENS,
                    messages=[dict(role="system", content=SYSTEM_PROMPT),
                              dict(role="user", content=f"Passages:\n{passage_block(passages)}\n\nQuestion: {query}")])
        r = session.post(url, headers={"Authorization": f"Bearer {api_key}"}, json=body, timeout=timeout or cfg.LLM_TIMEOUT_S)
        if r.status_code != 200:
            raise RuntimeError(f"chat endpoint returned {r.status_code}")
        return r.json()["choices"][0]["message"]["content"].strip()

    return run


def llm_from_settings(lookup):
    """Build the language model hook from settings. `lookup(name)` returns a string or an empty value.

    ANTHROPIC_API_KEY selects the Anthropic API. Otherwise LLM_API_KEY selects an OpenAI-compatible endpoint, with
    optional LLM_BASE_URL, LLM_MODEL and LLM_TIMEOUT (seconds, raise it for a slow local model). With neither, returns None and answers stay extractive.
    """
    key = lookup("ANTHROPIC_API_KEY")
    if key:
        return make_llm(key, lookup("LLM_MODEL") or None)
    key = lookup("LLM_API_KEY")
    if key:
        timeout = lookup("LLM_TIMEOUT")
        return make_chat_llm(key, lookup("LLM_BASE_URL") or None, lookup("LLM_MODEL") or None,
                             timeout=float(timeout) if timeout.replace(".", "", 1).isdigit() else None)
    return None


def grounded(text, n_sources):
    """True when the text cites at least one source and only sources that exist."""
    cited = {int(x) for x in CITE_RE.findall(text or "")}
    return bool(cited) and max(cited) <= n_sources and min(cited) >= 1


def answer(R, query, method, k=3, min_score=None, llm=None, allowed=None, spread=False):
    """Answer a question. Returns a dict with `status` (answered, related or no_guidance), passages, sentences and text.

    `allowed` is an optional boolean mask over the retriever's chunks, for example a document type or year filter.
    With `spread` the extractive answer takes the best sentence of each source, which suits questions about several cases.
    """
    query = clean(query)
    passages = R.top_chunks(method, query, k=k, allowed=allowed)
    floor = threshold()[0] if min_score is None else min_score
    score = top_score(R, query, allowed)
    hits, share = coverage(query, passages)
    res = dict(query=query, method=method, score=score, min_score=floor, passages=passages, sentences=[], text="",
               mode="extractive", topic_words_found=hits)
    if not passages:
        res["status"] = "no_guidance"
        return res
    strong = score >= floor
    close = hits >= cfg.RELATED_MIN_TERMS and share >= cfg.RELATED_MIN_SHARE
    if not strong and not close:
        res["status"] = "no_guidance"
        return res
    res["status"] = "answered" if strong else "related"
    res["sentences"] = best_sentence_per_source(query, passages) if spread or not strong else best_sentences(query, passages)
    if llm is not None and strong:
        try:
            text = llm(query, passages)
        except Exception:
            text = ""
        if grounded(text, len(passages)):
            res["text"], res["mode"] = text, "model"
    if not res["text"]:
        if res["sentences"]:
            res["text"] = " ".join(f"{s['text']} [{s['source']}]" for s in res["sentences"])
        else:
            excerpt = clean(passages[0]["text"])[:300].rsplit(" ", 1)[0]
            res["text"] = f"{excerpt} ... [1]"
    return res
