
"""
Stage 06T — 2026 ONE-SHOT Out-of-Time Evaluation v1
====================================================

OFFICIAL revised temporal evaluation:

    2025 -> model development / selection / final lock
    2026 -> out-of-time evaluation

This script DOES NOT train or tune any model.

It:
1. Verifies the final Stage06D pre-2026 lock.
2. Loads the locked Stage06A v1.1 ExtraTrees model retained by Stage06D.
3. Reads CURRENT production Stage04 v2 + Stage05 v1.4 from SQLite.
4. Keeps only 2026 Stage05 ground-truth-eligible events.
5. Enforces 2025-training-group vs 2026-test-group disjointness.
6. Reconstructs exactly the baseline Stage06A feature set.
7. Predicts once.
8. Reports GT-weighted Macro-F1, Balanced Accuracy,
   per-class Precision/Recall/F1, confusion matrices and majority baseline.
9. Saves immutable evaluation evidence.

IMPORTANT:
- No model fitting.
- No threshold tuning.
- No probability calibration.
- No feature changes.
- No second model-selection round after seeing this result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


YEAR = 2026
LABELS = ["UP", "DOWN", "NEUTRAL"]

NUMERIC_FEATURES = [
    "sentiment_score_v2",
    "sentiment_confidence_v2",
    "positive_prob",
    "negative_prob",
    "neutral_prob",
    "rule_positive_strength",
    "rule_negative_strength",
    "rule_score",
    "rule_mixed",
    "transaction_context",
    "manual_review_required_v2",
    "match_score",
    "direct_mention_count",
    "historical_ar_volatility",
    "estimation_observations",
    "title_char_count",
    "title_word_count",
    "context_word_count",
]

CATEGORICAL_FEATURES = [
    "sentiment_label_v2",
    "decision_source",
    "target_classification",
    "match_tier",
    "article_context",
    "event_alignment",
    "relation_to_primary",
    "article_role",
    "collection_status",
]


def root_path(value=".") -> Path:
    return Path(value).resolve()


def db_path(root: Path) -> Path:
    return root / "data" / "database" / "stock_intelligence.db"


def final_lock_path(root: Path) -> Path:
    return (
        root
        / "historical_workspaces"
        / "stage06_2025"
        / "model"
        / "stage06_FINAL_pre2026_lock_after_06d_v1_1.json"
    )


def training_manifest_path(root: Path) -> Path:
    return (
        root
        / "historical_workspaces"
        / "stage06_2025"
        / "model"
        / "stage06_2025_training_manifest_v1_1.csv"
    )


def output_dir(root: Path) -> Path:
    return root / "evaluation_2026" / "stage06_out_of_time"


def audit_dir(root: Path) -> Path:
    return root / "data" / "audit"


def completion_marker(root: Path) -> Path:
    return (
        audit_dir(root)
        / "stage06_2026_one_shot_out_of_time_audit_v1.json"
    )


def testing_register_path(root: Path) -> Path:
    return audit_dir(root) / "testing_register.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def verify_final_lock(root: Path) -> tuple[dict, Path]:
    lock_p = final_lock_path(root)
    lock = load_json(lock_p)

    if lock.get("2026_test_data_seen") is not False:
        raise RuntimeError(
            "Final lock does not confirm that 2026 test data was unseen."
        )

    if lock.get("all_2025_tuning_stopped") is not True:
        raise RuntimeError(
            "Final lock does not confirm that all 2025 tuning stopped."
        )

    decision = str(lock.get("adoption_decision", ""))
    if decision != "KEEP_STAGE06A_V1_1_BASELINE":
        raise RuntimeError(
            f"Unexpected final Stage06D decision: {decision}"
        )

    model_p = Path(str(lock.get("model_path", "")))

    if not model_p.exists():
        raise FileNotFoundError(
            f"Locked model is missing: {model_p}"
        )

    expected_hash = str(lock.get("model_sha256", "")).strip()
    actual_hash = sha256(model_p)

    if expected_hash and actual_hash != expected_hash:
        raise RuntimeError(
            "Locked model SHA256 no longer matches the final lock manifest."
        )

    return lock, model_p


def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        """
        SELECT COUNT(*)
        FROM sqlite_master
        WHERE type='table' AND name=?
        """,
        (name,),
    ).fetchone()
    return bool(row and row[0])


def load_current_2026_data(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = db_path(root)

    if not path.exists():
        raise FileNotFoundError(path)

    with sqlite3.connect(path) as conn:
        required_tables = [
            "news_company_sentiment_v2",
            "news_price_reaction",
        ]

        missing = [
            t for t in required_tables
            if not table_exists(conn, t)
        ]

        if missing:
            raise RuntimeError(
                "Production SQLite is missing required current table(s): "
                + ", ".join(missing)
            )

        s4 = pd.read_sql_query(
            "SELECT * FROM news_company_sentiment_v2",
            conn,
        )

        s5 = pd.read_sql_query(
            "SELECT * FROM news_price_reaction",
            conn,
        )

    return s4, s5


def build_test_dataset(
    root: Path,
    s4: pd.DataFrame,
    s5: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    for df in (s4, s5):
        df.columns = [str(c) for c in df.columns]

    required_s4 = {
        "news_id",
        "security_id",
        "group_id",
        "sentiment_label_v2",
        "sentiment_score_v2",
    }
    required_s5 = {
        "news_id",
        "security_id",
        "event_date",
        "reaction_label",
        "ground_truth_eligible",
        "ground_truth_weight",
    }

    missing_s4 = sorted(required_s4 - set(s4.columns))
    missing_s5 = sorted(required_s5 - set(s5.columns))

    if missing_s4:
        raise RuntimeError(
            f"Stage04 v2 table missing columns: {missing_s4}"
        )
    if missing_s5:
        raise RuntimeError(
            f"Stage05 table missing columns: {missing_s5}"
        )

    s4 = s4.copy()
    s5 = s5.copy()

    s5["event_date"] = pd.to_datetime(
        s5["event_date"],
        errors="coerce",
    )

    gt_eligible = pd.to_numeric(
        s5["ground_truth_eligible"],
        errors="coerce",
    ).fillna(0).astype(int).eq(1)

    test_s5 = s5[
        gt_eligible
        & s5["event_date"].notna()
        & s5["event_date"].dt.year.eq(YEAR)
    ].copy()

    if test_s5.empty:
        raise RuntimeError(
            "No 2026 ground-truth-eligible Stage05 events are available."
        )

    if test_s5[["news_id", "security_id"]].duplicated().any():
        dup = int(
            test_s5[
                ["news_id", "security_id"]
            ].duplicated().sum()
        )
        raise RuntimeError(
            f"2026 Stage05 GT data has {dup} duplicate news/security pairs."
        )

    if s4[["news_id", "security_id"]].duplicated().any():
        # Keep latest/current row only, but report it.
        s4 = (
            s4
            .drop_duplicates(
                ["news_id", "security_id"],
                keep="last",
            )
            .copy()
        )

    gt_cols = [
        "news_id",
        "security_id",
        "event_id",
        "event_date",
        "event_alignment",
        "historical_ar_volatility",
        "estimation_observations",
        "reaction_label",
        "ground_truth_weight",
        "ground_truth_eligible",
        "reaction_quality_status",
        "event_status",
    ]
    gt_cols = [c for c in gt_cols if c in test_s5.columns]

    data = s4.merge(
        test_s5[gt_cols],
        on=["news_id", "security_id"],
        how="inner",
        validate="one_to_one",
    )

    lost_after_join = len(test_s5) - len(data)

    if data.empty:
        raise RuntimeError(
            "2026 Stage04/Stage05 join produced zero rows."
        )

    data["target"] = (
        data["reaction_label"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    invalid_target = int(
        (~data["target"].isin(LABELS)).sum()
    )
    if invalid_target:
        raise RuntimeError(
            f"{invalid_target} invalid 2026 target labels."
        )

    data["sample_weight"] = pd.to_numeric(
        data["ground_truth_weight"],
        errors="coerce",
    ).fillna(0.0)

    if (data["sample_weight"] <= 0).any():
        raise RuntimeError(
            "2026 test contains non-positive ground_truth_weight."
        )

    # Enforce group-disjointness with 2025 official training data.
    train_manifest_p = training_manifest_path(root)
    if not train_manifest_p.exists():
        raise FileNotFoundError(train_manifest_p)

    train_manifest = pd.read_csv(
        train_manifest_p,
        dtype=str,
    ).fillna("")

    training_groups = set(
        train_manifest["group_id"]
        .astype(str)
        .str.strip()
    )

    data_groups = (
        data["group_id"]
        .astype(str)
        .str.strip()
    )

    overlap_mask = data_groups.isin(training_groups)
    overlap_rows = int(overlap_mask.sum())
    overlap_groups = int(
        data.loc[
            overlap_mask,
            "group_id",
        ].astype(str).nunique()
    )

    if overlap_rows:
        data = data[
            ~overlap_mask
        ].copy()

    if data.empty:
        raise RuntimeError(
            "All 2026 rows were removed by group-disjointness."
        )

    # Exact Stage06A baseline derived features.
    title = (
        data["title"]
        if "title" in data.columns
        else pd.Series("", index=data.index)
    ).fillna("").astype(str)

    context = (
        data["sentiment_context"]
        if "sentiment_context" in data.columns
        else pd.Series("", index=data.index)
    ).fillna("").astype(str)

    data["title_char_count"] = title.str.len()
    data["title_word_count"] = title.str.split().str.len()
    data["context_word_count"] = context.str.split().str.len()

    # Defensive feature completion exactly as Stage06A did.
    missing_numeric = []
    missing_categorical = []

    for c in NUMERIC_FEATURES:
        if c not in data.columns:
            data[c] = np.nan
            missing_numeric.append(c)

    for c in CATEGORICAL_FEATURES:
        if c not in data.columns:
            data[c] = "UNKNOWN"
            missing_categorical.append(c)

    audit = {
        "stage05_2026_gt_rows_before_stage04_join": int(len(test_s5)),
        "rows_lost_stage04_join": int(lost_after_join),
        "training_group_overlap_rows_removed": overlap_rows,
        "training_group_overlap_groups_removed": overlap_groups,
        "final_test_rows": int(len(data)),
        "effective_gt_weight": float(
            data["sample_weight"].sum()
        ),
        "test_period_min": str(
            data["event_date"].min().date()
        ),
        "test_period_max": str(
            data["event_date"].max().date()
        ),
        "missing_numeric_features_filled_nan": missing_numeric,
        "missing_categorical_features_filled_unknown": missing_categorical,
    }

    return data.reset_index(drop=True), audit


def align_probabilities(
    probabilities: np.ndarray,
    classes: np.ndarray,
) -> np.ndarray:
    classes = np.asarray(classes).astype(str)

    aligned = np.zeros(
        (len(probabilities), len(LABELS)),
        dtype=float,
    )

    lookup = {
        cls: idx
        for idx, cls in enumerate(classes)
    }

    for j, label in enumerate(LABELS):
        idx = lookup.get(label)
        if idx is None:
            raise RuntimeError(
                f"Locked model is missing class {label}. "
                f"Available classes={classes.tolist()}"
            )
        aligned[:, j] = probabilities[:, idx]

    row_sum = aligned.sum(axis=1)

    if np.any(row_sum <= 0):
        raise RuntimeError(
            "Locked model returned invalid probability rows."
        )

    return aligned / row_sum[:, None]


def metric_bundle(
    y_true: pd.Series,
    y_pred: np.ndarray,
    weights: np.ndarray,
) -> tuple[dict, pd.DataFrame, np.ndarray, np.ndarray]:
    yt = y_true.astype(str).to_numpy()
    yp = np.asarray(y_pred).astype(str)

    p_w, r_w, f_w, support_w = (
        precision_recall_fscore_support(
            yt,
            yp,
            labels=LABELS,
            sample_weight=weights,
            zero_division=0,
        )
    )

    p_r, r_r, f_r, support_r = (
        precision_recall_fscore_support(
            yt,
            yp,
            labels=LABELS,
            zero_division=0,
        )
    )

    weighted_cm = confusion_matrix(
        yt,
        yp,
        labels=LABELS,
        sample_weight=weights,
    )

    raw_cm = confusion_matrix(
        yt,
        yp,
        labels=LABELS,
    )

    metrics = {
        "gt_weighted_macro_f1": float(
            f1_score(
                yt,
                yp,
                labels=LABELS,
                average="macro",
                sample_weight=weights,
                zero_division=0,
            )
        ),
        "raw_macro_f1": float(
            f1_score(
                yt,
                yp,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "gt_weighted_accuracy": float(
            accuracy_score(
                yt,
                yp,
                sample_weight=weights,
            )
        ),
        "raw_accuracy": float(
            accuracy_score(yt, yp)
        ),
        "gt_weighted_balanced_accuracy": float(
            balanced_accuracy_score(
                yt,
                yp,
                sample_weight=weights,
            )
        ),
        "raw_balanced_accuracy": float(
            balanced_accuracy_score(
                yt,
                yp,
            )
        ),
        "UP_recall": float(r_w[0]),
        "DOWN_recall": float(r_w[1]),
        "NEUTRAL_recall": float(r_w[2]),
        "directional_mean_recall": float(
            (r_w[0] + r_w[1]) / 2.0
        ),
    }

    per_class = pd.DataFrame({
        "label": LABELS,
        "weighted_precision": p_w,
        "weighted_recall": r_w,
        "weighted_f1": f_w,
        "weighted_support": support_w,
        "raw_precision": p_r,
        "raw_recall": r_r,
        "raw_f1": f_r,
        "raw_support": support_r,
    })

    return metrics, per_class, weighted_cm, raw_cm


def derive_2025_majority_label(root: Path) -> str:
    p = training_manifest_path(root)
    train = pd.read_csv(
        p,
        dtype=str,
    ).fillna("")

    if "target" not in train.columns:
        raise RuntimeError(
            "2025 training manifest has no target column."
        )

    w = pd.to_numeric(
        train["sample_weight"],
        errors="coerce",
    ).fillna(0.0)

    totals = {
        label: float(
            w[
                train["target"]
                .astype(str)
                .eq(label)
            ].sum()
        )
        for label in LABELS
    }

    return max(
        totals.items(),
        key=lambda item: item[1],
    )[0]


def upsert_testing_register(
    root: Path,
    audit: dict,
    audit_path: Path,
) -> None:
    p = testing_register_path(root)

    old = (
        pd.read_csv(
            p,
            dtype=str,
        ).fillna("")
        if p.exists()
        else pd.DataFrame()
    )

    m = audit["model_metrics"]

    new = pd.DataFrame([
        {
            "test_key": "06T_2026_ONE_SHOT_OUT_OF_TIME_TEST",
            "stage": "06",
            "component": "Short-Term Direction Prediction",
            "test_name": "2026 one-shot out-of-time evaluation",
            "test_type": "Final temporal model evaluation",
            "period": (
                f"{audit['dataset']['test_period_min']} "
                f"to {audit['dataset']['test_period_max']}"
            ),
            "metric": (
                "GT-weighted Macro-F1 / Balanced Accuracy / "
                "per-class Precision-Recall-F1 / Directional Mean Recall"
            ),
            "result": (
                f"rows={audit['dataset']['final_test_rows']}; "
                f"weighted_macro_f1={m['gt_weighted_macro_f1']:.4f}; "
                f"balanced_acc={m['gt_weighted_balanced_accuracy']:.4f}; "
                f"UP_recall={m['UP_recall']:.4f}; "
                f"DOWN_recall={m['DOWN_recall']:.4f}; "
                f"NEUTRAL_recall={m['NEUTRAL_recall']:.4f}"
            ),
            "status": audit["evaluation_status"],
            "evidence_file": str(audit_path),
        },
    ])

    if (
        not old.empty
        and "test_key" in old.columns
    ):
        old = old[
            ~old["test_key"].isin(
                set(new["test_key"])
            )
        ].copy()

    pd.concat(
        [old, new],
        ignore_index=True,
    ).to_csv(
        p,
        index=False,
        encoding="utf-8-sig",
    )


def run(project_root=".") -> None:
    root = root_path(project_root)

    # One-shot guard.
    existing = completion_marker(root)
    if existing.exists():
        old = load_json(existing)
        raise RuntimeError(
            "The official 2026 one-shot test has already been completed.\n"
            f"Existing result: {existing}\n"
            f"Weighted Macro-F1: "
            f"{old.get('model_metrics', {}).get('gt_weighted_macro_f1')}\n"
            "Do not rerun/tune after the official test."
        )

    lock, model_p = verify_final_lock(root)

    s4, s5 = load_current_2026_data(root)

    data, dataset_audit = build_test_dataset(
        root,
        s4,
        s5,
    )

    model = joblib.load(model_p)

    features = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
    )

    print("=" * 96)
    print(
        "STAGE 06T — 2026 ONE-SHOT OUT-OF-TIME EVALUATION"
    )
    print("=" * 96)
    print("Model training           : DISABLED")
    print("Model tuning             : DISABLED")
    print("Model                    :", model_p)
    print("Model SHA256             :", sha256(model_p))
    print("2025 tuning              : STOPPED / LOCKED")
    print("Test year                : 2026")
    print(
        "Test period              :",
        dataset_audit["test_period_min"],
        "->",
        dataset_audit["test_period_max"],
    )
    print(
        "GT-eligible rows         :",
        f"{dataset_audit['final_test_rows']:,}",
    )
    print(
        "Effective GT weight      :",
        f"{dataset_audit['effective_gt_weight']:.3f}",
    )
    print(
        "2025 group overlap removed:",
        dataset_audit[
            "training_group_overlap_rows_removed"
        ],
    )
    print("=" * 96)

    pred = model.predict(
        data[features]
    )

    if hasattr(model, "predict_proba"):
        raw_prob = model.predict_proba(
            data[features]
        )
        classes = model.classes_
        prob = align_probabilities(
            raw_prob,
            classes,
        )
    else:
        prob = np.full(
            (len(data), 3),
            np.nan,
        )

    weights = (
        data["sample_weight"]
        .astype(float)
        .to_numpy()
    )

    (
        model_metrics,
        per_class,
        weighted_cm,
        raw_cm,
    ) = metric_bundle(
        data["target"],
        pred,
        weights,
    )

    # Predeclared majority baseline based ONLY on 2025 training distribution.
    majority_label = derive_2025_majority_label(root)

    baseline_pred = np.repeat(
        majority_label,
        len(data),
    )

    (
        baseline_metrics,
        baseline_per_class,
        baseline_weighted_cm,
        baseline_raw_cm,
    ) = metric_bundle(
        data["target"],
        baseline_pred,
        weights,
    )

    # Maturity/status: evaluation is "FINAL" only if sample/class support is
    # reasonably substantial. This does not change or tune the model.
    raw_counts = (
        data["target"]
        .value_counts()
        .to_dict()
    )

    mature = bool(
        len(data) >= 500
        and raw_counts.get("UP", 0) >= 30
        and raw_counts.get("DOWN", 0) >= 30
        and raw_counts.get("NEUTRAL", 0) >= 30
    )

    evaluation_status = (
        "FINAL_OUT_OF_TIME_EVALUATION"
        if mature
        else "PRELIMINARY_OUT_OF_TIME_EVALUATION"
    )

    out = output_dir(root)
    out.mkdir(
        parents=True,
        exist_ok=True,
    )
    audit_dir(root).mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions = data[
        [
            c for c in [
                "event_id",
                "news_id",
                "group_id",
                "security_id",
                "stock_code",
                "company_name",
                "event_date",
                "published_datetime",
                "title",
                "sentiment_label_v2",
                "sentiment_score_v2",
                "ground_truth_weight",
                "target",
            ]
            if c in data.columns
        ]
    ].copy()

    predictions["prediction"] = pred

    if not np.isnan(prob).all():
        predictions["prob_UP"] = prob[:, 0]
        predictions["prob_DOWN"] = prob[:, 1]
        predictions["prob_NEUTRAL"] = prob[:, 2]

    predictions["correct"] = (
        predictions["target"]
        .astype(str)
        .eq(
            predictions["prediction"]
            .astype(str)
        )
    ).astype(int)

    predictions_path = (
        out
        / "stage06_2026_one_shot_predictions_v1.csv"
    )
    per_class_path = (
        out
        / "stage06_2026_per_class_metrics_v1.csv"
    )
    weighted_cm_path = (
        out
        / "stage06_2026_weighted_confusion_matrix_v1.csv"
    )
    raw_cm_path = (
        out
        / "stage06_2026_raw_confusion_matrix_v1.csv"
    )

    predictions.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig",
    )

    per_class.to_csv(
        per_class_path,
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        weighted_cm,
        index=[f"TRUE_{x}" for x in LABELS],
        columns=[f"PRED_{x}" for x in LABELS],
    ).to_csv(
        weighted_cm_path,
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        raw_cm,
        index=[f"TRUE_{x}" for x in LABELS],
        columns=[f"PRED_{x}" for x in LABELS],
    ).to_csv(
        raw_cm_path,
        encoding="utf-8-sig",
    )

    audit = {
        "audit_version": "STAGE06_2026_ONE_SHOT_V1",
        "evaluation_status": evaluation_status,
        "protocol": "2025_DEVELOPMENT_TO_2026_OUT_OF_TIME_EVALUATION",
        "model_training_in_this_script": False,
        "model_tuning_in_this_script": False,
        "post_test_tuning_permitted": False,

        "revised_protocol_note": (
            "The revised Stage06A-D model-development scripts did not read "
            "2026 test data. Legacy earlier Stage06 experiments that used "
            "2026 are treated as exploratory and are excluded from the "
            "revised 2025-only model-selection protocol."
        ),

        "final_lock": {
            "lock_path": str(final_lock_path(root)),
            "adoption_decision": lock.get(
                "adoption_decision"
            ),
            "selected_candidate": lock.get(
                "selected_candidate"
            ),
            "selected_family": lock.get(
                "selected_family"
            ),
            "model_path": str(model_p),
            "model_sha256": sha256(model_p),
            "all_2025_tuning_stopped": lock.get(
                "all_2025_tuning_stopped"
            ),
        },

        "dataset": {
            **dataset_audit,
            "raw_class_counts": {
                label: int(
                    raw_counts.get(label, 0)
                )
                for label in LABELS
            },
        },

        "model_metrics": model_metrics,

        "per_class_metrics": (
            per_class
            .set_index("label")
            .to_dict("index")
        ),

        "majority_baseline": {
            "label": majority_label,
            **baseline_metrics,
        },

        "improvement_over_majority_baseline": {
            "weighted_macro_f1_absolute": float(
                model_metrics[
                    "gt_weighted_macro_f1"
                ]
                - baseline_metrics[
                    "gt_weighted_macro_f1"
                ]
            ),
            "weighted_macro_f1_relative": (
                float(
                    (
                        model_metrics[
                            "gt_weighted_macro_f1"
                        ]
                        - baseline_metrics[
                            "gt_weighted_macro_f1"
                        ]
                    )
                    / baseline_metrics[
                        "gt_weighted_macro_f1"
                    ]
                )
                if baseline_metrics[
                    "gt_weighted_macro_f1"
                ] > 0
                else None
            ),
            "balanced_accuracy_absolute": float(
                model_metrics[
                    "gt_weighted_balanced_accuracy"
                ]
                - baseline_metrics[
                    "gt_weighted_balanced_accuracy"
                ]
            ),
        },

        "maturity_check": {
            "minimum_total_rows": 500,
            "minimum_rows_per_class": 30,
            "passed": mature,
        },

        "evidence": {
            "predictions": str(
                predictions_path
            ),
            "per_class_metrics": str(
                per_class_path
            ),
            "weighted_confusion_matrix": str(
                weighted_cm_path
            ),
            "raw_confusion_matrix": str(
                raw_cm_path
            ),
        },

        "completed_at": datetime.now().isoformat(
            timespec="seconds"
        ),

        "final_rule": (
            "This is the official revised 2026 out-of-time evaluation. "
            "Do not modify model/features/weights/calibration based on "
            "these results. Any later model version must be documented "
            "as a new future experiment, not as a correction to this test."
        ),
    }

    audit_path = completion_marker(root)
    audit_path.write_text(
        json.dumps(
            audit,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )

    summary_path = (
        out
        / "stage06_2026_one_shot_summary_v1.csv"
    )

    pd.DataFrame([
        {
            "evaluation_status": evaluation_status,
            "test_rows": len(data),
            "effective_gt_weight": (
                dataset_audit[
                    "effective_gt_weight"
                ]
            ),
            "test_start": (
                dataset_audit[
                    "test_period_min"
                ]
            ),
            "test_end": (
                dataset_audit[
                    "test_period_max"
                ]
            ),
            **model_metrics,
            "majority_label": majority_label,
            "majority_weighted_macro_f1": (
                baseline_metrics[
                    "gt_weighted_macro_f1"
                ]
            ),
            "weighted_macro_f1_gain_vs_majority": (
                audit[
                    "improvement_over_majority_baseline"
                ][
                    "weighted_macro_f1_absolute"
                ]
            ),
        }
    ]).to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    upsert_testing_register(
        root,
        audit,
        audit_path,
    )

    print("\n" + "=" * 96)
    print(
        "STAGE 06T — OFFICIAL 2026 OUT-OF-TIME RESULT"
    )
    print("=" * 96)
    print(
        "Evaluation status        :",
        evaluation_status,
    )
    print(
        "Test rows                :",
        f"{len(data):,}",
    )
    print(
        "Effective GT weight      :",
        f"{dataset_audit['effective_gt_weight']:.3f}",
    )
    print(
        "Class counts             :",
        {
            label: int(
                raw_counts.get(label, 0)
            )
            for label in LABELS
        },
    )
    print("-" * 96)
    print(
        "GT-weighted Macro-F1     :",
        f"{model_metrics['gt_weighted_macro_f1']:.4f}",
    )
    print(
        "Raw Macro-F1             :",
        f"{model_metrics['raw_macro_f1']:.4f}",
    )
    print(
        "GT-weighted Balanced Acc :",
        f"{model_metrics['gt_weighted_balanced_accuracy']:.4f}",
    )
    print(
        "GT-weighted Accuracy     :",
        f"{model_metrics['gt_weighted_accuracy']:.4f}",
    )
    print(
        "UP Recall                :",
        f"{model_metrics['UP_recall']:.4f}",
    )
    print(
        "DOWN Recall              :",
        f"{model_metrics['DOWN_recall']:.4f}",
    )
    print(
        "NEUTRAL Recall           :",
        f"{model_metrics['NEUTRAL_recall']:.4f}",
    )
    print(
        "Directional Mean Recall  :",
        f"{model_metrics['directional_mean_recall']:.4f}",
    )
    print("-" * 96)
    print(
        "2025-derived majority    :",
        majority_label,
    )
    print(
        "Majority weighted F1     :",
        f"{baseline_metrics['gt_weighted_macro_f1']:.4f}",
    )
    print(
        "Absolute F1 gain         :",
        f"{audit['improvement_over_majority_baseline']['weighted_macro_f1_absolute']:+.4f}",
    )
    print("-" * 96)
    print("Per-class weighted metrics:")
    print(
        per_class[
            [
                "label",
                "weighted_precision",
                "weighted_recall",
                "weighted_f1",
                "weighted_support",
            ]
        ].to_string(index=False)
    )
    print("-" * 96)
    print(
        "Predictions              :",
        predictions_path,
    )
    print(
        "Audit                    :",
        audit_path,
    )
    print(
        "2025 tuning after result : NOT PERMITTED"
    )
    print("=" * 96)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        default=".",
    )
    args = parser.parse_args()
    run(args.project_root)
