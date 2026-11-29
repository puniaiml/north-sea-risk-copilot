"""Pure helpers behind the Streamlit app: query building, method choice and the core-only retriever."""

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import retrieval

CLASS_NAMES = ["Normal", "Warning", "Critical"]
RISK_PHRASE = {0: "routine offshore operations weather monitoring", 1: "offshore operations in rising wind and waves precautions",
               2: "offshore operations in severe weather suspend transfers heavy weather"}
FEATURE_PHRASES = [
    ("gust", "wind gusts"), ("wind", "high wind"), ("steepness", "steep waves"), ("wave", "wave height swell sea state"),
    ("pressure", "falling pressure weather deterioration"), ("marine_stress", "wind and waves combined"),
]


def driver_phrases(driver_names, limit=3):
    """Plain phrases for the strongest driving features, without repeats."""
    out = []
    for name in driver_names:
        for key, phrase in FEATURE_PHRASES:
            if key in name and phrase not in out:
                out.append(phrase)
                break
        if len(out) == limit:
            break
    return out


def build_query(risk_class, driver_names, note=""):
    """Search text from the predicted class, the main drivers and the technician's note."""
    parts = [RISK_PHRASE[int(risk_class)], *driver_phrases(driver_names), (note or "").strip()]
    return " ".join(p for p in parts if p)


def best_method(results_path=None, default="hybrid"):
    """Retrieval method with the highest MRR in the benchmark results, or the default when there are none."""
    path = Path(results_path or cfg.RETRIEVAL_RESULTS_PATH)
    if not path.exists():
        return default
    try:
        methods = json.load(open(path))["methods"]
        return max(methods, key=lambda m: methods[m]["mrr"])
    except (KeyError, ValueError):
        return default


def core_retriever(chunks, embeddings, encode, core_only=True):
    """Retrievers over the core offshore chunks, or over all chunks. Without embeddings or an encoder it is BM25 only.

    Returns (retrievers, available_methods).
    """
    mask = np.array([bool(c.get("core", False)) or not core_only for c in chunks])
    subset = [c for c, keep in zip(chunks, mask) if keep] or list(chunks)
    if not mask.any():
        mask = np.ones(len(chunks), dtype=bool)
    if embeddings is not None and encode is not None and len(embeddings) == len(chunks):
        return retrieval.Retrievers(subset, np.asarray(embeddings)[mask], encode), list(retrieval.METHODS)
    dummy = np.zeros((len(subset), 1), dtype=np.float32)
    return retrieval.Retrievers(subset, dummy, lambda texts: np.zeros((len(texts), 1), dtype=np.float32)), ["bm25"]


GUIDANCE_TYPES = ("hse_bulletin", "hse_notice", "hse_offshore_page", "guidance", "regulation", "standard")


def year_of(date):
    """Four digit year from an ISO-like date string, or None."""
    d = str(date or "")[:4]
    return int(d) if d.isdigit() and 1900 <= int(d) <= 2100 else None


def source_kind(doc_type):
    """Group document types into guidance (regulator notices, guidelines) and incident reports."""
    return "Guidance and notices" if doc_type != "maib_report" else "Incident reports"


def filter_mask(chunks, kinds=None, min_year=None, keep_undated=True):
    """Boolean mask over chunks for chosen kinds (from source_kind) and a first year. None means no filter."""
    mask = np.ones(len(chunks), dtype=bool)
    for i, c in enumerate(chunks):
        if kinds is not None and source_kind(c.get("doc_type", "")) not in kinds:
            mask[i] = False
        if min_year is not None:
            y = year_of(c.get("date"))
            if (y is None and not keep_undated) or (y is not None and y < min_year):
                mask[i] = False
    return mask


def corpus_summary(chunks):
    """Documents and chunks by kind, source and year, as a list of dicts."""
    docs = {}
    for c in chunks:
        d = docs.setdefault(c["doc_id"], dict(kind=source_kind(c.get("doc_type", "")), source=c.get("source", ""),
                                              year=year_of(c.get("date")), chunks=0))
        d["chunks"] += 1
    return list(docs.values())


INCIDENT_RE = re.compile(r"\b(accidents?|incidents?|previous|previously|past|happened|occurred|history|cases?|examples?|lessons?|"
                         r"fatal\w*|collisions?|failures?|injur\w*)\b", re.I)
SOURCES_DEFAULT = 3
SOURCES_INCIDENT = 6


def is_incident_question(question):
    """True when the question asks about past events, which need several sources rather than one."""
    return INCIDENT_RE.search(question or "") is not None


def default_sources(question):
    """Number of sources to retrieve: more for questions about past incidents."""
    return SOURCES_INCIDENT if is_incident_question(question) else SOURCES_DEFAULT
