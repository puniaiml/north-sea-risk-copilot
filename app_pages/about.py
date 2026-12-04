import streamlit as st

import app_data
import config as cfg

res = app_data.artifacts().results
th = res["thresholds"]
sens = app_data.json_file(str(cfg.MODELS_DIR / "sensitivity_guide_default" / "results.json"))
live_shift = app_data.json_file(str(cfg.MODELS_DIR / "live_shift.json"))

st.markdown(f"""
The copilot forecasts hazardous working conditions at eight North Sea sites for the next
{res['horizon_hours']} hours and finds UK safety guidance that matches the hazard. It is coursework for
CS5079 Applied AI at the University of Aberdeen.

### How it works
- **Data:** Hourly wind, pressure and temperature from the Open-Meteo archive, and wave height, period and
  direction from the Open-Meteo ERA5-Ocean model, 2020 to November 2026.
- **Target:** The worst class over the next {res['horizon_hours']} hours. An hour is **Critical** when
  {th['wind_col'].replace('_', ' ')} reaches {th['wind_crit']} m/s or wave height reaches {th['wave_crit']} m,
  and **Warning** from {th['wind_warn']} m/s or {th['wave_warn']} m.
- **Split by time:** Train up to 2024, choose the model on 2025, report on 2026. The 2026 year was also looked at for the extended and class-weighted versions. The hours just before each
  boundary are dropped so no target looks into the next period.
- **Model:** {res['winner']} on the extended inputs: recent wind and wave history, trends, time of day and year,
  and summaries of the other sites. The Critical class counts {res['critical_weight']} times as much in training.
  The Performance page shows the scores against the baseline.
- **Baseline:** Persistence, where the next {res['horizon_hours']} hours are assumed to look like the current hour.
- **Guidance:** A corpus of MAIB investigation reports, HSE offshore notices, bulletins and information sheets,
  and a few added MCA and IMCA guidance notes, split into 200-word passages. Search uses BM25 keywords (the best method
  in our benchmark), with MiniLM embeddings and a hybrid of the two available when the embedding model is installed.
  Answers are sentences copied from the top passages, with source numbers. If the best keyword score is below a calibrated
  limit the app says it found no guidance, and shows related passages only when they share the question's topic words.

### Limitations
- The thresholds are assumptions taken from published operating limits, not limits for a specific vessel or
  operation.
""" + (f"""- With the looser '{sens['threshold_set']}' thresholds the chosen model changes to {sens['winner']},
  so results depend on this choice.
""" if sens else "") + """- The model learns from reanalysis data. Live mode feeds it Open-Meteo's forecast models instead""" + (f""". With archived
  forecast values as inputs on the 2026 hours, macro-F1 is {live_shift['forecast_inputs']['macro_f1']:.3f} against
  {live_shift['reanalysis_inputs']['macro_f1']:.3f}, and Critical recall {live_shift['forecast_inputs']['critical_recall']:.1%} against
  {live_shift['reanalysis_inputs']['critical_recall']:.1%}.
""" if live_shift else """, so live forecasts may be less accurate than the test scores.
""") + """- The model predicts when wind and wave limits are crossed, not accidents.
- The safety corpus is mostly older incident reports, and no document in it states transfer or lifting limits as numbers.
  Answers are sentences copied from the sources, never generated text. The retrieval benchmark has 28 scored queries, marked by two raters, a team member and ChatGPT.
- Site coordinates are approximate, and nearby points share one coarse wave grid cell.
- Test replay uses a sample of 400 hours per site from 2026. Live mode forecasts the latest complete hour
  from Open-Meteo, and its outcome is only known 6 hours later.
- Retrieved passages are pointers to the source documents and do not replace them.

**Decision support for coursework only. Not for operational use.**

### Data and licences
Weather and sea-state data: [Open-Meteo](https://open-meteo.com), used under their free non-commercial terms
with attribution. Safety documents: [MAIB reports on GOV.UK](https://www.gov.uk/maib-reports) and the
[HSE offshore pages](https://www.hse.gov.uk/offshore/), Open Government Licence.
MCA guidance (MGN 654) is on [GOV.UK](https://www.gov.uk/government/publications/mgn-654-mf-offshore-renewable-energy-installations-orei-safety-response)
under the same licence. The IMCA walk to work information note is published by
[IMCA](https://www.imca-int.com/) and is quoted in short passages with a link to the original.
Code libraries (Streamlit, pandas, scikit-learn, XGBoost, rank_bm25, sentence-transformers) are open source and credited in the repository.
""")
