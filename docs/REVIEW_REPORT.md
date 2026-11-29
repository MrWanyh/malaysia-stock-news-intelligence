# Portfolio review report

**Review scope:** supplied selection of Python sources, two original dependency lists, and the final dashboard + daily refresh scripts. Static inspection only; no training/data refresh was run.

## Verified

- Final dashboard entry: `app_final_v11_4_6_ultrafast_navigation.py` launched through the user's batch file on Streamlit port 8522.
- Daily refresh stages invoke collection, grouping, matching, cached sentiment, SQLite sync, and cached market reaction in order.
- The extra required local module `company_sentiment_pipeline_v1.py` was provided.
- Direct local `import` dependencies among supplied Python scripts have matching filenames.
- All Python files in this prepared package parse successfully using the local interpreter.

## Remaining blockers before publishing as a runnable project

1. **Data/model portability:** actual SQLite database, locked ExtraTrees model, and 2026 test assets are not provided. Current README labels this a code preview, not turnkey demo.
2. **Dependency verification:** `requirements.txt` is an inferred consolidated dependency list, not a tested lockfile. Confirm it in an isolated environment.
3. **Secrets and legal review:** filename/static-pattern checks are insufficient to prove that code contains no credentials or that extracted financial-news data can be redistributed. Manually examine endpoints, keys, article content and terms.
4. **Results verification:** the three headline F1 values now match author-supplied audit text. Independent recomputation from predictions, binary hash verification and leakage checks remain outstanding.
5. **Root-relative layout:** scripts may assume specific working-directory paths beyond Python imports. Do not move modules into `src/` without path-by-path testing.
6. **Portfolio presentation:** five screenshots are now included. Confirm privacy/licensing, independent evaluation reproducibility, and tested setup steps before using this as a public runnable-project claim.

## Test status

- Python AST parsing: performed.
- Direct static imports: inspected.
- Full isolated install: not performed.
- Streamlit UI end-to-end: not performed.
- Daily refresh/network/data ingestion: not performed.
- Model evaluation reproducibility: not performed.


## Screenshot review (22 November 2026)

Five real local UI screenshots are included (dashboard, company intelligence, news intelligence, prediction monitor and model evaluation), cropped to the content area. The originals displayed `Intelligence Refresh: Status Failed`; the repository does not assert successful refresh operation. The evaluation page shows 2025 F1 0.3931, 2026 F1 0.3708 and baseline 0.3009, but the dashboard source also uses those values as fallback constants if audit JSON is absent. The screenshots are verified as images of the UI, not as independently reproduced research metrics.

## Evaluation evidence update (29 November 2026)

The supplied Stage06D, lock and 2026 test audit texts agree on the model SHA-256 and headline F1 metrics. Selected fields are published as a sanitized excerpt, not original audit files. See [MODEL_EVALUATION.md](MODEL_EVALUATION.md). Earlier exploratory use of 2026 data is disclosed. No new execution or independent security review was performed.
