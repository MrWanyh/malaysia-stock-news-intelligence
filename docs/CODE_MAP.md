# Code map

All source files intentionally remain in the repository root. The daily orchestrator launches scripts by relative filename and the Streamlit app uses `Path(__file__).resolve().parent` for resource lookups.

| Area | Files |
|---|---|
| Dashboard | `app_final_v11_4_6_ultrafast_navigation.py`, `watchlist_store_v11.py` |
| Refresh coordination | `daily_intelligence_refresh_v11_4_4_fast_sentiment.py` |
| Stage 01 - Collection | `news_collection_pipeline_v3.py` |
| Stage 02 - Grouping | `stage02_daily_fast_resume_v2.py`, `news_grouping_pipeline_v3.py` |
| Stage 03 - Bursa matching | `news_stock_matching_pipeline_v4_7_1_verified_historical_reference_fix.py` |
| Stage 04 - Sentiment | `stage04_daily_fast_cached_sentiment_v1.py`, `company_sentiment_pipeline_v2.py`, `company_sentiment_pipeline_v1.py` |
| Stage 05 - SQLite sentiment sync | `sentiment_v2_sqlite_sync.py` |
| Stage 06 - Market reaction | `stage05_daily_fast_cached_v2_1.py`, `price_reaction_pipeline_v1_4.py` |
| Training & validation | `stage06a_2025_only_model_development_v1_1.py`, `stage06b_2025_only_model_enhancement_v1.py`, `stage06c_2025_direction_balanced_selection_v1.py`, `stage06d_2025_final_bounded_experiment_v1_1.py` |
| Out-of-time test | `stage06t_2026_one_shot_out_of_time_test_v1.py` |
| Security reference tool | `bursa_security_master_v4_6_6_verified_historical_cache_fix.py` |

Note: Stage 01–06 is the **daily refresh execution sequence**. The Stage06-prefixed model-development scripts follow a separate research-stage numbering convention.
