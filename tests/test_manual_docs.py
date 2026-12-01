"""Offline tests of adding manually downloaded documents."""

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import add_manual_docs as am
import build_chunks as bc
import config as cfg

BODY = ("Crew transfer must be suspended when the significant wave height exceeds the limit in the transfer plan. " * 20)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "CORPUS_DIR", tmp_path / "corpus")
    monkeypatch.setattr(cfg, "DOCS_PATH", tmp_path / "corpus" / "documents.jsonl")
    monkeypatch.setattr(cfg, "SCRAPE_LOG_PATH", tmp_path / "corpus" / "scrape_log.csv")
    folder = tmp_path / "manual"
    folder.mkdir()
    (folder / "a.txt").write_text(BODY)
    (folder / "b.htm").write_text(f"<html><body><main><h1>B</h1><p>{BODY}</p></main></body></html>")
    (folder / "short.txt").write_text("too short")
    rows = [dict(file="a.txt", title="Offshore wind farm transfer guideline", source="G+", doc_type="guidance", url="https://x/a", date="2025-05-22"),
            dict(file="b.htm", title="Offshore notice", source="MCA", doc_type="guidance", url="https://x/b", date="2024"),
            dict(file="short.txt", title="Short", source="G+", doc_type="guidance", url="https://x/c", date=""),
            dict(file="missing.pdf", title="Missing", source="G+", doc_type="guidance", url="https://x/d", date=""),
            dict(file="a.txt", title="Dup", source="G+", doc_type="guidance", url="https://x/a", date="")]
    with open(folder / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=am.REQUIRED)
        w.writeheader()
        w.writerows(rows)
    return folder


def test_add_documents_and_chunk_them(setup, tmp_path):
    saved, skipped = am.add(setup / "manifest.csv")
    assert saved == 2
    reasons = dict(skipped)
    assert reasons["short.txt"] == "too little text" and reasons["missing.pdf"] == "file not found"
    docs = [json.loads(line) for line in open(cfg.DOCS_PATH)]
    assert {d["url"] for d in docs} == {"https://x/a", "https://x/b"} and docs[0]["date"] == "2025-05-22"
    chunks = bc.build(cfg.DOCS_PATH, tmp_path / "chunks.jsonl")
    assert chunks["date"].tolist()[0] == "2025-05-22" and chunks["core"].any()
    again, skipped2 = am.add(setup / "manifest.csv")
    assert again == 0 and ("a.txt", "already in corpus") in skipped2


def test_manifest_needs_columns(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text("file,title\na,b\n")
    with pytest.raises(SystemExit):
        am.add(p)


class FakeResponse:
    def __init__(self, status, content):
        self.status_code, self.content = status, content


def test_download_url_fetches_missing_file(setup, monkeypatch):
    calls = []
    monkeypatch.setattr(am.requests, "get", lambda url, **kw: calls.append(url) or FakeResponse(200, BODY.encode()))
    with open(setup / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=am.REQUIRED + ["download_url"])
        w.writeheader()
        w.writerow(dict(file="new.txt", title="New guidance", source="IMCA", doc_type="guidance", url="https://x/n", date="2018-02", download_url="https://x/new.txt"))
    saved, skipped = am.add(setup / "manifest.csv")
    assert saved == 1 and calls == ["https://x/new.txt"] and (setup / "new.txt").exists()


def test_download_reports_non_pdf_and_http_errors(setup, monkeypatch):
    monkeypatch.setattr(am.requests, "get", lambda url, **kw: FakeResponse(200, b"<html>login</html>"))
    assert "not a PDF" in am.download("https://x/a.pdf", setup / "a.pdf") and not (setup / "a.pdf").exists()
    monkeypatch.setattr(am.requests, "get", lambda url, **kw: FakeResponse(403, b""))
    assert am.download("https://x/b.pdf", setup / "b.pdf") == "download failed: HTTP 403"
