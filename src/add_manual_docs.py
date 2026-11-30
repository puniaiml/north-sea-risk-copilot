"""Add documents you downloaded yourself to the corpus.

Use this for recent guidance that is free to read but awkward to scrape, such as industry good practice
guidelines or government notices. Put the files in data/raw/manual/ and describe each in
data/raw/manual/manifest.csv with the columns:

    file,title,source,doc_type,url,date

file      name of the file inside data/raw/manual (pdf, htm, html, txt or md)
title     the document's real title
source    publisher, for example G+ or MCA
doc_type  guidance, regulation or standard. Anything except maib_report counts as guidance in the app.
url       the public page where the document is published. The app links to it as the citation.
date      publication date as YYYY-MM-DD, or just the year. Take it from the publisher's page.

An optional column download_url holds a direct link to the file. When the file is missing, the script
downloads it into data/raw/manual from your own computer, so you need not save it by hand.

Only add documents you are allowed to use. Keep the files themselves out of the repository (data/raw is ignored).
After adding, run: python src/build_chunks.py, then python src/build_embeddings.py if you use dense search.

Usage:
    python src/add_manual_docs.py
"""

import csv
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import scrape_corpus as sc

REQUIRED = ["file", "title", "source", "doc_type", "url", "date"]


def read_text(path):
    """Return (text, has_pdf) for a supported file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return sc.pdf_to_text(path.read_bytes()), True
    if suffix in (".htm", ".html"):
        return sc.html_to_text(path.read_text(encoding="utf-8", errors="ignore"))[1], False
    if suffix in (".txt", ".md"):
        return "\n".join(sc.clean(line) for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()), False
    raise ValueError(f"unsupported file type {suffix}")


def download(url, path):
    """Download url to path. Returns an empty string on success, otherwise the reason it failed."""
    try:
        r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0 (compatible; CS5079-student-project)"})
    except requests.RequestException as exc:
        return f"download failed: {type(exc).__name__}"
    if r.status_code != 200:
        return f"download failed: HTTP {r.status_code}"
    if path.suffix.lower() == ".pdf" and not r.content.startswith(b"%PDF"):
        return "download is not a PDF (the site may require a login or a click-through)"
    path.write_bytes(r.content)
    return ""


def add(manifest=None, folder=None):
    """Add every manifest row that is new. Returns (saved, skipped) where skipped holds (file, reason) pairs."""
    manifest = Path(manifest or cfg.MANUAL_MANIFEST)
    folder = Path(folder or manifest.parent)
    known = sc.load_known()
    saved, skipped = 0, []
    with open(manifest, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"manifest.csv lacks columns: {missing}")
        for row in reader:
            name = row["file"].strip()
            if not name:
                continue
            if row["url"] in known:
                skipped.append((name, "already in corpus"))
                continue
            path = folder / name
            link = (row.get("download_url") or "").strip()
            if not path.exists() and link:
                reason = download(link, path)
                if reason:
                    skipped.append((name, reason))
                    continue
            if not path.exists():
                skipped.append((name, "file not found"))
                continue
            try:
                text, has_pdf = read_text(path)
            except Exception as exc:
                skipped.append((name, f"could not read: {type(exc).__name__}"))
                continue
            if len(text) < cfg.MIN_CHARS:
                skipped.append((name, "too little text"))
                continue
            sc.save_doc(row["source"].strip(), row["doc_type"].strip() or "guidance", row["url"].strip(), row["title"].strip(),
                        row["date"].strip(), text, has_pdf)
            sc.log_row(row["source"].strip(), row["url"].strip(), "saved_manual", len(text))
            known.add(row["url"])
            saved += 1
    return saved, skipped


def main():
    """Run the import and print the outcome."""
    if not cfg.MANUAL_MANIFEST.exists():
        raise SystemExit(f"{cfg.MANUAL_MANIFEST} not found. Copy data/manual_manifest_template.csv there and edit it.")
    saved, skipped = add()
    print(f"Added {saved} documents.")
    for name, why in skipped:
        print(f"Skipped {name}: {why}")
    print("Now run: python src/build_chunks.py")


if __name__ == "__main__":
    main()
