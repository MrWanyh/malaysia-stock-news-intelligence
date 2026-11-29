# Malaysia Stock News Intelligence

**Final Year Project | Business Intelligence · NLP · Financial News Analytics · Machine Learning**

A Python-based research and analytics system for collecting Malaysian business news, grouping related reports, identifying directly affected Bursa Malaysia companies, estimating **company-specific sentiment**, evaluating subsequent market-adjusted price reactions and showing **UP / NEUTRAL / DOWN classification signals** in a Streamlit dashboard.

> **Research / decision-support only.** Predictions are model classifications, not investment recommendations or reliable probabilities of future returns. No automated trading.

## What this project demonstrates

- **End-to-end data workflow:** collection → grouping → company matching → sentiment → SQLite sync → market-reaction analysis.
- **NLP / financial sentiment:** target-specific evidence, FinBERT and financial-event rules; the same article can affect different companies differently.
- **Market-event analytics:** evaluate market-adjusted abnormal returns (AR) and cumulative abnormal returns (CAR).
- **Machine learning:** ExtraTrees direction classifier selected under a revised 2025-only development protocol and evaluated on 2026 data using a locked model; the test script reports no training or tuning.
- **User-facing BI:** Streamlit + Plotly dashboard for company intelligence, searchable stories, watchlists, prediction monitoring, model evaluation and refresh status.
- **Operational tooling:** a six-stage daily refresh runner with logs, lock handling, status tracking, manual triggers and stage-resume support.

## System overview

```text
News Collection (Stage 01)
      ↓
Chronological News Grouping (Stage 02)
      ↓
Bursa Company Matching (Stage 03)
      ↓
Target-specific FinBERT / rule sentiment (Stage 04)
      ↓
SQLite Sentiment Sync
      ↓
Market-adjusted Price Reaction (Stage 05)
      ↓
SQLite analytics tables ───────────────┐
                                        ↓
2025 model development → locked model → Streamlit dashboard
2026 one-shot out-of-time evaluation ──┘
```

**Important distinction:** daily refresh updates analytical data; it does **not** retrain or tune the locked ExtraTrees model.

## Dashboard features

- Market overview and sentiment mix
- Company intelligence, candlestick charts and related news
- News search, directly matched companies and target-specific story analysis
- Personal company / story watchlists (locally stored)
- Prediction probabilities and delayed ground-truth outcome review
- Model evaluation and background pipeline status

### Dashboard screenshots

These are **real screenshots of the local Streamlit application**, cropped to focus on the main content area. They are not mockups. The screenshots illustrate a historical dashboard selection of **12 September–12 October 2026** and are not a live market feed.

**1. Market intelligence overview** — article and matched-company counts, company-target sentiment distribution and locked-model signal mix.

![Market Intelligence Dashboard showing news and company counts, sentiment breakdown and model signal distribution](docs/screenshots/01_dashboard.png)

**2. Company intelligence** — Bursa ticker lookup, company-specific summary, outcome status and interactive candlestick-chart interface. The screenshot shows only the upper portion of the chart.

![Company Intelligence page with a Bursa company selected and an interactive candlestick chart](docs/screenshots/02_company_intelligence.png)

**3. News intelligence** — searchable Malaysian business-news feed, source and sentiment filters, company matching, and story-analysis actions.

![News Intelligence page showing story search, filtering and company-linked articles](docs/screenshots/03_news_intelligence.png)

**4. Prediction monitor** — individual event classifications, UP / NEUTRAL / DOWN scores, confidence filtering and pending outcome maturity.

![Prediction Monitor showing signal counts and an example three-class classification](docs/screenshots/04_prediction_monitor.png)

**5. Model evaluation** — 2025 model-development validation compared with the intended 2026 out-of-time test, including class-level recall. The displayed F1 values match the author-supplied evaluation audit records; the model has not been independently rerun.

![Model Evaluation page displaying the ExtraTrees EXP1 comparison chart and evaluation metric cards; displayed F1 values match supplied audit records](docs/screenshots/05_model_evaluation.png)

**Example interface counts, not model-performance metrics:** The selected dashboard period displayed 724 collected articles and 112 matched companies. The Prediction Monitor displayed 195 signals, including 28 UP, 149 NEUTRAL and 18 DOWN classifications. These counts do **not** establish predictive accuracy or investment profitability.

**Capture limitations:** The original sidebar showed `Intelligence Refresh — Status: Failed` at capture time. Cropping the sidebar does not imply the refresh service was healthy; the dashboard was rendering previously available data. All five screenshots show the actual local UI, not mockups. They demonstrate interface behavior and displayed data, **not** that the refresh pipeline is currently working or that the model-evaluation metrics have been independently reproduced. The evaluation view reads local audit JSON when available but otherwise uses built-in fallback metric values.


## Source layout

Python entry points have deliberately **retained their original filenames and project-root locations** to preserve existing imports and relative-path assumptions. See [CODE_MAP.md](docs/CODE_MAP.md) for the mapping from production stages to files. This is preferable to an untested directory refactor.

## Setup (requires access to compatible, authorized data)

Requirements: Python 3.11 is a suggested starting point; the actual environment has **not** been reproduced and package-version compatibility still needs testing.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app_final_v11_4_6_ultrafast_navigation.py --server.port 8522
```

Visit `http://localhost:8522` if the browser does not open automatically.

**Not a turnkey demo:** the repository intentionally does **not** contain the actual research SQLite database, model artifact, historical workspace or 2026 out-of-time prediction CSV. The dashboard expects `data/database/stock_intelligence.db`, and the prediction feed expects a model under `historical_workspaces/stage06_2025/model/` or a CSV in `evaluation_2026/stage06_out_of_time/`. Without these resources, portions of the dashboard will not run as shown. See [SETUP_AND_DATA.md](docs/SETUP_AND_DATA.md).

## Results and evaluation

The author-supplied Stage06D audit, final model-lock manifest and 2026 test audit report consistent model identity and evaluation metrics. The revised development protocol uses 2025 data (6,463 records); the final 2026 test uses 4,030 records from 2 January to 17 August 2026, after removing one overlapping training-group record.

| Metric | 2025 validation | 2026 test | 2026 majority baseline |
|---|---:|---:|---:|
| Ground-truth-weighted Macro-F1 | 0.3931 | 0.3708 | 0.3009 |
| Balanced accuracy (GT-weighted) | 43.51% | 39.07% | 33.33% |
| UP recall | 24.87% | 23.84% | 0.00% |
| DOWN recall | 35.07% | 21.38% | 0.00% |
| NEUTRAL recall | 70.60% | 72.00% | 100.00% |

**Key finding:** ExtraTrees EXP1 improved GT-weighted Macro-F1 by 0.0699 (23.21% relative) over the always-NEUTRAL baseline. Raw accuracy was lower than the baseline (62.85% vs 81.17%); 81.17% of test records were NEUTRAL. Directional recall remained limited, and validation-to-test performance declined. These results do not establish trading profitability.

The final model was retained after none of five additional candidates met all predefined adoption criteria. The lock and test audits record the same model SHA-256. Earlier exploratory experiments used 2026 data; they were excluded from the revised protocol, but prior exposure limits claims of a completely untouched holdout.

See [Model evaluation](docs/MODEL_EVALUATION.md) and [sanitized audit excerpts](docs/evidence/model_evaluation_audit_excerpt.json). Values were cross-checked against the author-supplied audit text, not independently reproduced from the model or prediction CSV. The dashboard may display fallback constants if runtime audit files are absent.

## Data provenance and limitations

- Business news sources and linked articles may be copyright-protected. Full article text and collected databases are omitted pending publication-rights review.
- Price information and Bursa security information may carry provider-specific usage terms.
- Temporal leakage should be checked before using any dataset for trading-oriented claims; market outcomes are evaluated after the corresponding reaction window matures.
- FinBERT downloads model assets through the third-party model ecosystem when run; follow the relevant licenses and platform terms.
- See [REVIEW_REPORT.md](docs/REVIEW_REPORT.md) for publication blockers and remaining tests.

## Current repository status

**Portfolio source-code preview.** Reviewed for Python syntax and direct local import presence, but **not yet executed end-to-end**. No claims of deployment, 100% reproducibility or production accuracy are made.
