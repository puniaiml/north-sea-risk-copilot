# North Sea Offshore Operations Risk & Safety Copilot

CS5079 Applied AI, CA1 Task 1 (University of Aberdeen). Forecasts hazardous North Sea working conditions for the next 6 hours and retrieves matching UK HSE and MAIB safety guidance with citations.

Weather and sea-state data: Open-Meteo (https://open-meteo.com), used under their free non-commercial terms with attribution.

## Deployment link:
North Sea Risk Assessment Copilot link: (https://north-sea-risk-copilot.streamlit.app)

## Setup

Python 3.11 recommended.

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Run order

1. `python src/collect_weather.py` downloads hourly data for every site in `src/config.py` and writes `data/raw/north_sea_metocean.csv`. Raw JSON goes to `data/raw/json/`. Every request is logged in `data/raw/collection_log.csv`. The script is resumable: run it again after a failure and it skips files already saved.
2. `python src/check_metocean.py` prints row counts, missing values, wave grid cells and site correlations. Fix every warning before moving on.
3. Offline self-test of the collector: `python -m pytest -q tests`.

4. `python src/diagnose_waves.py` shows where wave data is missing, if the checker reports gaps. Waves come from the Open-Meteo ERA5-Ocean model (0.5 degree grid), which covers the whole period.
5. `python src/scrape_corpus.py` builds the safety corpus from MAIB (GOV.UK Search API, report pages and PDFs) and HSE (offshore notices, safety bulletins, information sheets). It checks robots.txt for every host, waits 2 seconds between requests to the same host and writes `data/raw/corpus/documents.jsonl` and `data/raw/corpus/scrape_log.csv`. It is resumable. Use `--source hse` or `--source maib` to run one source, and `--limit 5` for a trial.
6. `python src/check_corpus.py` prints document counts, words, duplicates, log outcomes and an estimate of chunk count against the targets.

7. `python src/build_chunks.py` cleans the documents and writes `data/processed/chunks.jsonl`: 200-word chunks with a 40-word overlap, a `core` flag for offshore-operations documents, and the source URL on every chunk.

8. `python src/check_labels.py` prints class shares for each threshold set in `src/config.py` (training years, by year, by site, Critical hours in the test year).
9. `python src/train_models.py` builds labels and features, tunes Logistic Regression, Random Forest and XGBoost on the validation year, applies the selection rule, scores the 2026 test year once, and writes `models/best_model.joblib`, `scaler.joblib`, `features.joblib`, `feature_medians.joblib`, `results.json` and `data/processed/test_sample.csv`. Use `--thresholds guide_default --out-dir models/sensitivity_guide_default` for the sensitivity run, `--features extended --out-dir models/extended` for the extended feature set (longer history, recent maxima, direction and steepness features, site position and summaries of the other sites), `--critical-weight 1.5` to raise the Critical class sample weight, and `--quick` for a smoke test. A run with `--out-dir` leaves the main artefacts untouched and writes its own `test_sample.csv` there.

10. `python src/build_embeddings.py` embeds every chunk with MiniLM and saves `data/processed/embeddings.npy` (float16). It takes several minutes on a laptop CPU.
11. Retrieval benchmark. Each member writes 10 queries into `data/benchmark/queries.csv` (columns `qid,author,query`, see `queries_template.csv`). Use different wording and synonyms, because that is where BM25 and dense search differ. Then:
    - `python src/benchmark_retrieval.py pool --core-only` writes `data/benchmark/pool.csv`, the top 5 documents from each of BM25, dense and hybrid search for every query.
    - Mark the pool with `python src/mark_pool.py mark --rater yourname`. It shows each candidate in random order without the method, accepts 1 or 0, opens the page with `o`, saves after every mark and resumes where you stopped. Agree the rule in the group first (it is in the script's docstring) and mark independently. Then `python src/mark_pool.py merge nameA nameB` writes the agreed marks into `pool.csv`, lists disagreements in `data/benchmark/disagreements.csv` and prints agreement and Cohen's kappa. Resolve the blanks together before evaluating.
    - `python src/benchmark_retrieval.py evaluate --core-only` prints hit@3, recall@3, MRR and mean query time per method and writes `data/benchmark/retrieval_results.json`. Use `--core-only` in both steps so the benchmark searches the same offshore-focused corpus as the app. Running both without the flag gives the full-corpus comparison.

12. `python src/bootstrap_ci.py --split val base=models extended=models/extended` compares models with day-block bootstrap confidence intervals and paired differences. Use `--split val` to choose between models and `--split test` for the final report. A spec can pick a candidate, for example `rf=models:RandomForest`.

13. `python src/build_eda_summary.py` condenses the weather file into small tables under `data/processed/eda` for the app's data tab. Commit that folder.

14. `python src/calibrate_answer_threshold.py` uses the marked benchmark to choose the BM25 score below which the app says "no guidance found" (answerable versus unanswerable queries) and writes `data/benchmark/answer_threshold.json`. Run it after the benchmark and commit the file. Without it the app uses the default in `config.py` and says so.

15. Growing the corpus with documents you download yourself: put the files in `data/raw/manual/`, copy `data/manual_manifest_template.csv` to `data/raw/manual/manifest.csv`, fill in the real dates from each publisher's page (an optional `download_url` column lets the script download the file itself), then run `python src/add_manual_docs.py`, `python src/build_chunks.py` and, if you use dense search, `python src/build_embeddings.py`. Only add documents you are allowed to use and do not commit the files. The pool in `data/benchmark/` was marked on the original corpus. If `evaluate` is rerun after adding documents, passages from the new documents were never marked, so report which corpus the committed `retrieval_results.json` was produced on.

16. `python src/live_shift_check.py` downloads archived forecast-model values for the 2026 test period (Open-Meteo historical forecast API, cached in `data/raw/live_shift/`), builds the model inputs from them and scores the model on the same labels as the reanalysis test. It writes `models/live_shift.json`, which the Live tab quotes. Commit that file.

17. `streamlit run app.py` starts the copilot. The **Data** switch in the sidebar picks the mode:
    - **Test replay** replays the 2026 test sample in `data/processed/test_sample.csv` with the deployed model in `models/`. It needs no network apart from downloading MiniLM from Hugging Face the first time the Safety guidance page opens.
    - **Live** fetches the last 2 days for all eight sites from the Open-Meteo forecast and marine APIs (no key needed), builds the same features as training and forecasts the latest complete hour. Data is cached for 30 minutes and is not added to any training or test file. Each live forecast is appended to `data/live/forecast_log.csv` and scored once its 6-hour window has passed; the Model performance page summarises it. If Open-Meteo cannot be reached, the app says so and shows test replay. The live code is in `src/live_data.py` (tested in `tests/test_live_data.py`).

    Pages:
    - **Risk forecast**: pick a site and hour in the sidebar to see the forecast class and probabilities, the persistence forecast, the true outcome, conditions against the thresholds and the features behind the forecast. The hour filter can show only Critical hours, Critical hours the model missed or false alarms.
    - **Safety guidance**: ask any question, or start from a search built from the forecast hazard. The answer is a few sentences copied from the top passages, each tagged with its source number, followed by numbered source cards with links. If the best keyword score is below the calibrated limit (`data/benchmark/answer_threshold.json`) the page says no guidance was found, and when the closest passages still share the question's topic words it shows them as related background with a warning. Filters cover document type, year, undated documents and the number of sources. Dense and hybrid search appear only when `sentence-transformers` is installed (it is not in the deployment `requirements.txt`, so the deployed app uses BM25, which won the benchmark). Suggested searches come from `data/safety_guidance_suggestions.csv`. The answer logic is in `src/answer.py` and `src/copilot.py`.
    - **Model performance**: test scores, confusion matrix, results by month and site, bootstrap intervals, the measured effect of forecast-model inputs (`models/live_shift.json`), and the retrieval benchmark once `retrieval_results.json` exists.
    - **Data**: seasonal pattern, class balance, site correlation and corpus contents from the small tables in `data/processed/eda`.
    - **About**: method, data sources and limitations.

    The app logic is in `src/app_core.py` (tested in `tests/test_app_core.py`), cached loaders in `src/app_data.py` and the pages in `app_pages/`. `requirements.txt` lists only what the app needs, for deployment.
 

Live mode limits: the model was trained on reanalysis data and live values come from forecast models, so a small shift exists. `models/live_shift.json` (step 16) measures it, and the Model performance page shows the result. The site position features are set to their training values.
 
## Notes

- Site coordinates in `src/config.py` are approximate. Sites must be offshore and at least 50 km apart.
- Do not run the collector in a loop. The 1.5 second delay between requests is deliberate.
- Seeds are fixed where randomness is used, so results can be reproduced.
