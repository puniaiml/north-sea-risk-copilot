"""Cells for the exploratory data analysis section of the submission notebook."""


def add(md, code):
    """Append the EDA section using the notebook builder's md and code helpers."""
    md("""
## 4. Exploratory data analysis
Plots first, then what each one means for the model. Thresholds are the assumed class limits from `src/config.py`.
""")
    code("""
step(f"{PY} src/build_eda_summary.py", ["data/processed/eda/eda_facts.json"])
sys.path.insert(0, str(ROOT / "src"))
import config as cfg
TH = cfg.THRESHOLD_SETS[cfg.ACTIVE_THRESHOLDS]
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
COL = {"Normal": "#2a9d8f", "Warning": "#e9a23b", "Critical": "#d1495b"}
quality = pd.DataFrame({
    "hours": wx.groupby("site").size(),
    "first": wx.groupby("site")["time"].min().dt.date,
    "last": wx.groupby("site")["time"].max().dt.date,
    "missing_wind_%": wx.groupby("site")["wind_speed_100m"].apply(lambda s: 100 * s.isna().mean()).round(2),
    "missing_wave_%": wx.groupby("site")["wave_height"].apply(lambda s: 100 * s.isna().mean()).round(2),
})
quality
""")
    md("**4.1 Data quality.** Every site covers the same period with hourly rows. Small gaps are filled forward for up to three hours in preprocessing. Windows with longer gaps are dropped from training instead of being invented.")
    code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].hist(wx["wind_speed_100m"].dropna(), bins=60, color="#4c78a8")
axes[0].axvline(TH["wind_warn"], color=COL["Warning"], lw=2, label=f"Warning {TH['wind_warn']} m/s")
axes[0].axvline(TH["wind_crit"], color=COL["Critical"], lw=2, label=f"Critical {TH['wind_crit']} m/s")
axes[0].set(title="Wind speed at 100 m, all sites", xlabel="m/s", ylabel="hours"); axes[0].legend()
axes[1].hist(wx["wave_height"].dropna(), bins=60, color="#4c78a8")
axes[1].axvline(TH["wave_warn"], color=COL["Warning"], lw=2, label=f"Warning {TH['wave_warn']} m")
axes[1].axvline(TH["wave_crit"], color=COL["Critical"], lw=2, label=f"Critical {TH['wave_crit']} m")
axes[1].set(title="Significant wave height, all sites", xlabel="m", ylabel="hours"); axes[1].legend()
plt.tight_layout(); plt.show()
""")
    md("**4.2 Distributions.** Both variables are right-skewed. Most hours are calm and the dangerous hours sit in the tail beyond the lines, so the classes are imbalanced and plain accuracy would be misleading. This is why the project reports macro-F1 and Critical recall.")
    code("""
monthly = pd.read_csv(ROOT / "data/processed/eda/eda_monthly.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for site, g in monthly.groupby("site"):
    axes[0].plot(g["month"], g["wave_mean"], label=site)
    axes[1].plot(g["month"], g["wind_mean"], label=site)
axes[0].set(title="Mean wave height by month", xlabel="month", ylabel="m")
axes[1].set(title="Mean wind speed at 100 m by month", xlabel="month", ylabel="m/s")
axes[1].legend(fontsize=7, ncol=2)
for a in axes:
    a.set_xticks(range(1, 13))
plt.tight_layout(); plt.show()
""")
    md("**4.3 Seasonality.** Look at the curves: if winter months sit above summer at every site, month of year matters. The model has month and hour of day as sine and cosine features, and the time-based split puts a full later year in the test set so the test covers a whole season cycle.")
    code("""
cls = pd.read_csv(ROOT / "data/processed/eda/eda_class_share.csv")
order = ["Normal", "Warning", "Critical"]
by_year = cls.pivot_table(index="year", columns="class", values="hours", aggfunc="sum").fillna(0)[order]
by_site = cls.pivot_table(index="site", columns="class", values="hours", aggfunc="sum").fillna(0)[order]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
(by_year.div(by_year.sum(axis=1), axis=0) * 100).plot.bar(stacked=True, ax=axes[0], color=[COL[c] for c in order], width=0.8)
axes[0].set(title="Share of hours by class and year", ylabel="% of hours", xlabel="")
(by_site.div(by_site.sum(axis=1), axis=0) * 100).sort_values("Critical").plot.barh(stacked=True, ax=axes[1], color=[COL[c] for c in order], width=0.8)
axes[1].set(title="Share of hours by class and site", xlabel="% of hours", ylabel="")
plt.tight_layout(); plt.show()
print(by_year.astype(int))
""")
    md("**4.4 Class balance.** The target is the worst class in the next 6 hours. Normal dominates, Critical is the smallest class, and the shares differ between sites and between years. That is why the validation year is separate from the test year, why Critical recall is reported next to macro-F1, and why site identity and position are given to the model.")
    code("""
sample = wx[wx["site"] == "FortiesArea"].dropna(subset=["wave_height"]).set_index("time").sort_index().asfreq("h")
lags = range(1, 49)
ac = pd.DataFrame({"wave_height": [sample["wave_height"].autocorr(l) for l in lags],
                   "wind_speed_100m": [sample["wind_speed_100m"].autocorr(l) for l in lags]}, index=list(lags))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
ac.plot(ax=axes[0]); axes[0].axvline(6, color="grey", ls="--")
axes[0].set(title="Autocorrelation, Forties area (dashed: 6 h horizon)", xlabel="lag (hours)", ylabel="correlation")
sub = wx.sample(15000, random_state=0)
axes[1].scatter(sub["wind_speed_100m"], sub["wave_height"], s=4, alpha=0.25, color="#4c78a8")
axes[1].axvline(TH["wind_warn"], color=COL["Warning"]); axes[1].axhline(TH["wave_warn"], color=COL["Warning"])
axes[1].set(title="Wind against waves (15,000 sampled hours)", xlabel="wind speed 100 m (m/s)", ylabel="wave height (m)")
plt.tight_layout(); plt.show()
print("Autocorrelation of wave height at 6 hours:", round(ac.loc[6, "wave_height"], 3), "| at 24 hours:", round(ac.loc[24, "wave_height"], 3))
""")
    md("**4.5 Persistence and the wind-wave link.** High autocorrelation at 6 hours means the current class already predicts the next 6 hours well. That makes persistence a strong baseline, and the model has to beat it on the hours where conditions change. The scatter shows how wind and waves move together, with waves lagging the wind, which is why lagged and trend features are used.")
    code("""
corr = pd.read_csv(ROOT / "data/processed/eda/eda_corr.csv", index_col=0)
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(corr.values, cmap="viridis", vmin=corr.values.min(), vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right"); ax.set_yticks(range(len(corr)), corr.index)
for (i, j), v in np.ndenumerate(corr.values):
    ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white", fontsize=7)
ax.grid(False); ax.set_title("Wave height correlation between sites"); fig.colorbar(im); plt.tight_layout(); plt.show()
""")
    md("**4.6 Spatial link.** Nearby sites move together and distant ones less. The extended feature set adds summaries of the other sites, because a storm often reaches one site before another.")
    code("""
corp = pd.read_csv(ROOT / "data/processed/eda/eda_corpus.csv")
facts = json.load(open(ROOT / "data/processed/eda/eda_facts.json", encoding="utf-8"))
print({k: facts[k] for k in ("rows", "first_hour", "last_hour", "documents", "chunks", "core_documents", "core_chunks") if k in facts})
corp["group"] = corp["source"] + " / " + corp["doc_type"] + np.where(corp["core"], " (core)", "")
ax = corp.set_index("group")["documents"].sort_values().plot.barh(figsize=(8, 3.5), color="#4c78a8")
ax.set(title="Safety corpus: documents by source and type", xlabel="documents", ylabel="")
plt.tight_layout(); plt.show()
""")
    md("**4.7 The safety corpus.** The text side holds HSE and MAIB material. Only the core offshore documents are searched by default. The bars show which document types dominate, and the limits section explains what the corpus cannot answer.")
