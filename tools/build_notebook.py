"""Assemble the single submission notebook from the repository sources.

Every source file is embedded in a %%writefile cell, so the notebook alone
rebuilds the project. Run cells call the same scripts as the README and skip
a step when its output already exists (set FORCE = True to rerun).

Usage: python tools/build_notebook.py [output.ipynb]
"""
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eda_cells

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "notebooks" / "CS5079_Task1_North_Sea_Copilot.ipynb"

SOURCES = ["config", "collect_weather", "check_metocean", "diagnose_waves", "labels", "check_labels", "explain",
           "train_models", "bootstrap_ci", "scrape_corpus", "check_corpus", "build_chunks", "retrieval",
           "build_embeddings", "benchmark_retrieval", "mark_pool", "calibrate_answer_threshold", "answer",
           "copilot", "live", "build_eda_summary", "add_manual_docs", "live_shift_check", "app_core", "app_data", "live_data"]

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# North Sea Offshore Operations Risk & Safety Copilot
CS5079 Applied AI, CA1 Task 1. University of Aberdeen.

**Repository:** https://github.com/puniaiml/north-sea-risk-copilot
**Deployed app:** https://north-sea-risk-copilot.streamlit.app

Run the notebook top to bottom. Outputs are kept. Each run cell skips work whose output already exists, so a full run on a prepared repository takes minutes. Set `FORCE = True` in section 1 to rebuild everything (data collection and embeddings take hours).

| Section | Marking point |
|---|---|
| 2 Project definition | usefulness, data, why the data is sufficient |
| 3 Data collection | own data, own code |
| 4 Exploratory data analysis | understanding the data, why it is sufficient |
| 5 Preprocessing and features | preprocessing and feature engineering |
| 6 Candidate models and training | candidate models, training process |
| 7 Model choice | why this model and not the others |
| 8 Retrieval and answers | second component of the product |
| 9 Deployment | public link, tests |
| 10 Limits and credits | critical analysis, open-source credit |
""")

md("""
## 1. Setup
All source files are written from the next cells into `src/`, so this notebook is the only file needed.
""")
code("""
import json, os, subprocess, sys, textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT)
print("Project root:", ROOT)
PY = f'"{sys.executable}"'
FORCE = False
for sub in ("src", "app_pages", "data/raw", "data/processed", "data/benchmark", "models", "tests"):
    (ROOT / sub).mkdir(parents=True, exist_ok=True)


def sh(cmd):
    \"\"\"Run a shell command from the project root and stream its output.\"\"\"
    proc = subprocess.Popen(cmd, shell=True, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout:
        print(line, end="")
    code = proc.wait()
    if code:
        raise RuntimeError(f"command failed ({code}): {cmd}")


def step(cmd, outputs):
    \"\"\"Run cmd unless every output path exists and FORCE is False.\"\"\"
    if not FORCE and all((ROOT / o).exists() for o in outputs):
        print("Skipped, output exists:", ", ".join(outputs))
        return
    sh(cmd)
""")
code("""
sh(f"{PY} -m pip install -q pandas numpy scikit-learn xgboost joblib requests beautifulsoup4 rank_bm25 streamlit plotly pdfplumber pytest matplotlib")
""")

for name in SOURCES:
    code(f"%%writefile src/{name}.py\n" + (ROOT / "src" / f"{name}.py").read_text(encoding="utf-8").rstrip("\n"))
code("%%writefile app.py\n" + (ROOT / "app.py").read_text(encoding="utf-8").rstrip("\n"))
for page in sorted((ROOT / "app_pages").glob("*.py")):
    code(f"%%writefile app_pages/{page.name}\n" + page.read_text(encoding="utf-8").rstrip("\n"))
code("%%writefile requirements.txt\n" + (ROOT / "requirements.txt").read_text(encoding="utf-8").rstrip("\n"))

md("""
## 2. Project definition
**Problem.** Offshore crews, vessel masters and duty holders in the North Sea decide every day whether lifts, crew transfers and helicopter flights can go ahead. Wind and waves cause delays, injuries and deaths, and the relevant guidance is spread across long HSE and MAIB documents.

**Product.** One app with two parts. (1) A forecast of the worst hazard class in the next 6 hours (Normal, Warning, Critical) at 8 North Sea sites, from live and historical Open-Meteo data. (2) A question box that returns cited passages from HSE and MAIB safety material, so the person sees what the official guidance says next to the forecast.

**Why the data is sufficient.** Eight sites, hourly, 1 Jan 2020 to 10 Nov 2026 (about 481,000 rows) cover many storm seasons, and the time split holds out a whole later year for testing. The corpus holds 534 documents and 19,643 chunks, of which 93 core offshore documents (1,660 chunks) are searched by default.

**Label definition.** Class thresholds are taken from published guidance values (wind at 100 m 12.9 and 15.4 m/s, wave height 1.5 and 2.0 m). They are assumptions of this project, not official limits, and the model predicts threshold crossings, not accidents.
""")

md("## 3. Data collection (own code, Open-Meteo API)")
code("""
step(f"{PY} src/collect_weather.py", ["data/raw/north_sea_metocean.csv"])
step(f"{PY} src/check_metocean.py", [])
""")
code("""
wx = pd.read_csv(ROOT / "data/raw/north_sea_metocean.csv", parse_dates=["time"])
print(wx.shape, wx["time"].min(), "to", wx["time"].max())
wx.describe().T.round(2).head(20)
""")

eda_cells.add(md, code)

md("## 5. Preprocessing, labels and feature engineering")
code("""
step(f"{PY} src/check_labels.py", [])
""")
md("""
## 6. Candidate models and training
Logistic Regression, Random Forest and XGBoost are tuned on the 2025 validation year only. Training is before 2025, the test year is 2026, and a 6-hour purge separates the splits. A persistence baseline (next 6 hours equal now) is the benchmark to beat.
The selection rule is fixed before the test year is scored: size and latency limits, Critical recall within 0.03 of the best, then best validation macro-F1.
""")
code("""
step(f"{PY} src/train_models.py --out-dir models/base", ["models/base/results.json"])
step(f"{PY} src/train_models.py --features extended --out-dir models/extended", ["models/extended/results.json"])
step(f"{PY} src/train_models.py --features extended --critical-weight 1.5", ["models/best_model.joblib", "models/results.json"])
""")
code("""
res = json.load(open(ROOT / "models/results.json", encoding="utf-8"))
tbl = pd.DataFrame({k: {m: v.get(m) for m in ("val_macro_f1", "val_crit_recall", "test_macro_f1", "test_crit_recall")}
                    for k, v in res["models"].items()}).T.round(3)
print("Winner:", res["winner"], "| feature set:", res["feature_set"], "| critical weight:", res["critical_weight"])
tbl
""")
code("""
fig, ax = plt.subplots(figsize=(7, 3.5))
tbl[["val_macro_f1", "test_macro_f1"]].plot.bar(ax=ax)
ax.set_ylabel("macro-F1"); ax.set_ylim(0.6, 1); ax.set_title("Macro-F1 by model (validation 2025, test 2026)")
plt.xticks(rotation=20); plt.tight_layout(); plt.show()
""")

md("""
## 7. Why this model
The deployed model is XGBoost on the extended feature set with a Critical class weight of 1.5. It is chosen by the rule above, which uses validation data only. Evidence below: paired day-block bootstrap intervals on the 2026 test year, the persistence baseline, and the errors that remain.
The 2026 test year was looked at for the extended model and once more for the weighted model. This is a disclosed limit.
""")
code("""
step(f"{PY} src/bootstrap_ci.py --split test base=models/base extended=models/extended final=models", ["models/bootstrap_test.json"])
""")
md("""
**Forecast inputs instead of reanalysis.** The live tab feeds the model forecast-model values, but it was trained on reanalysis. The next cell downloads archived forecast values for the 2026 test period from the Open-Meteo historical forecast API, builds the inputs with the same code and scores the model on the same labels. This turns the main live-mode limit into a number.
""")
code("""
try:
    step(f"{PY} src/live_shift_check.py", ["models/live_shift.json"])
except RuntimeError as exc:
    print("Forecast comparison not run:", exc)
shift_path = ROOT / "models/live_shift.json"
if shift_path.exists():
    shift = json.load(open(shift_path, encoding="utf-8"))
    display(pd.DataFrame({k: {"macro_F1": shift[k]["macro_f1"], "Critical_recall": shift[k]["critical_recall"]}
                          for k in ("reanalysis_inputs", "forecast_inputs")}).T.round(3))
    display(pd.DataFrame(shift["input_bias"]).T.round(3))
""")
code("""
cm = np.array(res["models"][res["winner"]]["cm_test"])
fig, ax = plt.subplots(figsize=(4, 3.5))
ax.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    ax.text(j, i, f"{v:,}", ha="center", va="center")
ax.set_xticks(range(3), ["Normal", "Warning", "Critical"]); ax.set_yticks(range(3), ["Normal", "Warning", "Critical"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Test 2026 confusion matrix")
plt.tight_layout(); plt.show()
print("Missed Critical hours:", res["errors"]["missed_critical"], res["errors"]["missed_predicted_as"])
""")

md("""
## 8. Retrieval and cited answers
BM25, MiniLM dense embeddings and hybrid (reciprocal rank fusion) are compared on a benchmark of queries marked by one rater, core corpus only. The app uses the method with the best MRR. Answers are extractive: sentences copied from the top passages with source numbers, and a "no guidance found" reply when the best keyword score is below a calibrated threshold. No text generation model is used.
""")
code("""
step(f"{PY} src/scrape_corpus.py", ["data/raw/corpus/documents.jsonl"])
step(f"{PY} src/check_corpus.py", [])
step(f"{PY} src/build_chunks.py", ["data/processed/chunks.jsonl"])
""")
code("""
bench = ROOT / "data/benchmark/retrieval_results.json"
if bench.exists():
    rr = json.load(open(bench, encoding="utf-8"))
    display(pd.DataFrame(rr["methods"]).T.round(3))
else:
    print("Run the marking steps in the README (section 11), then src/benchmark_retrieval.py evaluate --core-only.")
""")
code("""
th = ROOT / "data/benchmark/answer_threshold.json"
print(th.read_text(encoding="utf-8") if th.exists() else "No calibrated threshold, the app uses the default in config.py")
""")
code("""
sys.path.insert(0, str(ROOT / "src"))
import answer, copilot, retrieval
R, methods = copilot.core_retriever(retrieval.load_chunks(), None, None)
for q in ["When should crew transfers to turbines stop because of wave height?", "What is the best pizza topping?"]:
    out = answer.answer(R, q, "bm25")
    print(q, "->", out["status"], f"(score {out['score']:.1f}, needed {out['min_score']:.1f}, topic words found together {out['topic_words_found']})")
    if out["status"] == "no_guidance":
        print("   No relevant passage in the corpus.\n")
        continue
    print(textwrap.fill(out["text"], 110))
    for i, p in enumerate(out["passages"], 1):
        print(f"   [{i}] {p.get('title', p.get('doc_id'))} | {p.get('source', '')} | {p.get('date', '')}")
    print()
""")

md("""
## 9. Deployment
The app is a Streamlit application deployed from the GitHub repository (main file `app.py`, Python 3.11). Pages: Risk forecast (test replay to 10 Nov 2026, and a Live mode that uses the Open-Meteo forecast and marine APIs with the same feature code as training), Safety guidance (cited answers), Model performance, Data, About.

**Public link:** https://north-sea-risk-copilot.streamlit.app

Screenshots of each tab are in the report. The test suite below runs offline.
""")
code("""
sh(f"{PY} -m pytest -q --color=no tests")
""")

md("""
## 10. Limits and credits
**Limits.** Thresholds are assumed. Training uses reanalysis data, live mode uses forecast models, and that shift is not measured. The test year was seen twice. The retrieval benchmark has 28 scored queries marked by one rater, and 12 of 40 queries had no relevant document. The corpus is mostly older MAIB incident reports and holds no document with transfer limits. Answers are extractive, so they can be less fluent than generated text. Treat all output as decision support, not as permission to operate.

**Credits.** Open-Meteo (weather, ERA5 and marine data; CC BY 4.0 for non-commercial use). scikit-learn, XGBoost, pandas, NumPy, Streamlit, Plotly, rank_bm25 (BM25Okapi), sentence-transformers with the all-MiniLM-L6-v2 model, pdfplumber, BeautifulSoup. Safety text from the UK HSE and MAIB under the Open Government Licence. The day-block bootstrap and the reciprocal rank fusion follow standard published descriptions (Cormack et al., 2009 for RRF). Library docstrings and examples were consulted, no code was copied from other projects. Replace this sentence if the team used any tutorial or blog code.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("Wrote", OUT, len(cells), "cells")
