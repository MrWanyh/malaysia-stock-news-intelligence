# Setup and data dependencies

## Code-only checkout

This checkout is a **portfolio review artifact** rather than a runnable replica. Real runtime data and model artifacts are deliberately excluded.

The core dashboard expects at least:

- `data/database/stock_intelligence.db` (or supported development DB)
- `historical_workspaces/stage06_2025/model/stage06_2025_locked_model_v1_1.joblib` for the locked classifier; if unavailable, the dashboard can fall back to `evaluation_2026/stage06_out_of_time/stage06_2026_one_shot_predictions_v1.csv`
- `data/audit/stage06_2025_model_development_audit_v1_1.json` and `data/audit/stage06_2026_one_shot_out_of_time_audit_v1.json` for independently verifiable evaluation reporting

Do **not** put an actual user watchlist DB or full-source copyrighted news archive in the public repository.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app_final_v11_4_6_ultrafast_navigation.py --server.port 8522
```

Linux/macOS virtual-environment activation uses `source .venv/bin/activate`. The refresh scheduler includes Windows-specific facilities; it may not work identically on other platforms.

## Future safe demo work

1. Design synthetic or permission-cleared records with the tables/columns read by the dashboard.
2. Replace copyrighted article bodies with short original summaries and source links, subject to use terms.
3. Validate resulting views and any predictions against allowed sample inputs.
4. Add small screenshots and a test script; do not claim full feature parity until tested.
5. Pin dependency versions using the actual working Python environment once reproduced.
