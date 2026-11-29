# Model evaluation

## Scope and provenance

This report summarizes three author-supplied audit records: `stage06_2025_final_06d_audit_v1_1.json`, `stage06_2026_one_shot_out_of_time_audit_v1.json`, and `stage06_FINAL_pre2026_lock_after_06d_v1_1.json`. The [sanitized evidence excerpt](evidence/model_evaluation_audit_excerpt.json) is a transcription of selected fields, not the original files or a cryptographically authenticated audit. No training, inference or metric recomputation from predictions was performed for this portfolio update.

## Development and model lock

The revised protocol reports chronological, group-disjoint validation on 2025 data (6,463 records; effective ground-truth weight 5,209). Stage06D evaluated two XGBoost candidates and three ExtraTrees/logistic-regression ensemble candidates. Adoption required weighted Macro-F1 ≥ 0.39, balanced accuracy ≥ 0.43 and directional mean recall ≥ 0.35. No new candidate met all criteria; the existing ExtraTrees EXP1 was retained (directional mean recall 0.2997, below the new-candidate threshold).

The lock records 29 August 2026, 13:19:40; the test audit records completion at 13:58:05 on the same date. The recorded SHA-256 matches across all three records. The actual model binary was not available for independent hashing. The test script reports no training or tuning and prohibits post-test tuning under this protocol.

## 2026 test dataset

| Item | Value |
|---|---:|
| Period | 2026-01-02 to 2026-08-17 |
| Rows before Stage04 join | 4,031 |
| Rows lost in join | 0 |
| Overlapping training-group rows removed | 1 |
| Final rows | 4,030 |
| Effective ground-truth weight | 3,178.5 |
| UP | 484 (12.01%) |
| DOWN | 275 (6.82%) |
| NEUTRAL | 3,271 (81.17%) |

## Results

| Metric | 2025 validation | 2026 test | 2026 majority baseline |
|---|---:|---:|---:|
| GT-weighted Macro-F1 | 0.3931 | 0.3708 | 0.3009 |
| GT-weighted balanced accuracy | 0.4351 | 0.3907 | 0.3333 |
| UP recall | 0.2487 | 0.2384 | 0 |
| DOWN recall | 0.3507 | 0.2138 | 0 |
| NEUTRAL recall | 0.7060 | 0.7200 | 1 |
| Directional mean recall | 0.2997 | 0.2261 | 0 |
| Raw accuracy | Not supplied | 0.6285 | 0.8117 |
| GT-weighted accuracy | Not supplied | 0.6332 | 0.8229 |
| Raw Macro-F1 | Not supplied | 0.3866 | 0.2987 |

2026 class-level metrics (ground-truth weighted):

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| UP | 0.1523 | 0.2384 | 0.1859 |
| DOWN | 0.1179 | 0.2138 | 0.1520 |
| NEUTRAL | 0.8380 | 0.7200 | 0.7745 |

The model exceeds the majority baseline by 0.06986 in GT-weighted Macro-F1 (23.21% relative) and 0.05740 in GT-weighted balanced accuracy. Its raw and weighted accuracy are lower than the majority baseline. Macro-F1 gives classes equal importance after ground-truth sample weighting; it is not overall accuracy. The directional precision and recall are low, and performance declines from validation to test.

## Limitations

- Earlier exploratory Stage06 experiments used 2026 data. The revised scripts report excluding it during model development, but this does not prove the entire research process was blind to 2026 outcomes. A fresh future holdout would strengthen the evidence.
- Audit safety checks and model hash are reported by the supplied records, not independently tested. Feature availability, leakage, calibration and trading profitability are not established.
- Original evaluation CSVs, model binary and full dataset are not distributed. The dashboard can use fallback metric constants. The original screenshot showed a failed refresh status; evaluation reporting does not establish current refresh health.
- The audit uses non-standard NaN for unavailable validation precision/F1 fields. These fields are omitted from the selected excerpt rather than treated as zero.
