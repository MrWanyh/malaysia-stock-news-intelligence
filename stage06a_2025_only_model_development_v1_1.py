
"""
Stage 06A — 2025-Only Direction Model Development v1.1
=====================================================
Official revised methodology for the supervisor's temporal design:

    2025 = model development / rolling validation / final training
    2026 = untouched out-of-time test (NOT read by this script)

This script:
1. Reads ONLY isolated 2025 Stage04 + Stage05 outputs.
2. Uses Stage05 ground_truth_eligible = 1 only.
3. Uses ground_truth_weight for shared stock-day events.
4. Builds leakage-safe pre-outcome features.
5. Performs chronological, group-disjoint rolling validation inside 2025.
6. Compares a small predeclared candidate set.
7. Selects model by mean GT-weighted Macro-F1.
8. Retrains the selected model on all eligible 2025 rows.
9. LOCKS and saves the model for a later one-shot 2026 evaluation.

It DOES NOT read any 2026 Stage06 evaluation data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


YEAR = 2025
TEST_YEAR = 2026
RANDOM_STATE = 606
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

FORBIDDEN_EXACT = {
    "abnormal_return_t0",
    "abnormal_return_t0_pct",
    "car_3d",
    "car_3d_pct",
    "event_day_reached",
    "event_id",
    "event_status",
    "ground_truth_eligible",
    "ground_truth_weight",
    "market_return_t0",
    "market_window_key",
    "pre_event_close",
    "price_data_status",
    "quality_flags",
    "reaction_label",
    "reaction_quality_status",
    "reaction_threshold_3d",
    "reaction_threshold_3d_pct",
    "same_security_event_date_count",
    "stock_return_t0",
    "tracking_id",
}
FORBIDDEN_PREFIXES = (
    "stock_return_",
    "market_return_",
    "abnormal_return_",
    "car_",
    "reaction_",
    "ground_truth_",
)

# Fixed before any 2026 test is read.
ROLLING_FOLDS = [
    {"fold": "F1", "train_end": "2025-04-30", "val_start": "2025-05-01", "val_end": "2025-06-30"},
    {"fold": "F2", "train_end": "2025-06-30", "val_start": "2025-07-01", "val_end": "2025-08-31"},
    {"fold": "F3", "train_end": "2025-08-31", "val_start": "2025-09-01", "val_end": "2025-10-31"},
    {"fold": "F4", "train_end": "2025-10-31", "val_start": "2025-11-01", "val_end": "2025-12-31"},
]


def root_path(value=".") -> Path:
    return Path(value).resolve()


def stage04_path(root: Path) -> Path:
    return (
        root / "historical_workspaces" / "stage04_2025"
        / "data" / "latest" / "company_sentiment_results_v2.csv"
    )


def stage05_path(root: Path) -> Path:
    return (
        root / "historical_workspaces" / "stage05_2025"
        / "data" / "latest" / "news_price_linkage.csv"
    )


def stage05_audit_path(root: Path) -> Path:
    return root / "data" / "audit" / "stage05_2025_annual_audit.json"


def workspace(root: Path) -> Path:
    return root / "historical_workspaces" / "stage06_2025"


def testing_register(root: Path) -> Path:
    return root / "data" / "audit" / "testing_register.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_stage05_pass(root: Path) -> dict:
    p = stage05_audit_path(root)
    if not p.exists():
        raise RuntimeError("Stage05 2025 annual audit is missing.")
    audit = json.loads(p.read_text(encoding="utf-8"))
    if str(audit.get("status", "")).upper() != "PASS":
        raise RuntimeError(f"Stage05 annual audit is {audit.get('status')}, not PASS.")
    return audit


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, dtype=str).fillna("")


def build_dataset(root: Path) -> pd.DataFrame:
    s4 = read_csv(stage04_path(root))
    s5 = read_csv(stage05_path(root))

    # Keep final GT-eligible 2025 event rows only.
    eligible = pd.to_numeric(
        s5["ground_truth_eligible"], errors="coerce"
    ).fillna(0).astype(int).eq(1)
    s5 = s5[eligible].copy()

    if s5.empty:
        raise RuntimeError("No Stage05 ground-truth-eligible 2025 events found.")

    # Stage04 is one row per news_id + security_id.
    if s4[["news_id", "security_id"]].duplicated().any():
        raise RuntimeError("Duplicate news_id + security_id in Stage04 results.")

    gt_cols = [
        "news_id", "security_id", "event_id", "event_date",
        "published_datetime_kl", "event_alignment",
        "historical_ar_volatility", "estimation_observations",
        "reaction_label", "ground_truth_weight",
        "ground_truth_eligible",
    ]
    gt_cols = [c for c in gt_cols if c in s5.columns]

    gt = s5[gt_cols].copy()

    data = s4.merge(
        gt,
        on=["news_id", "security_id"],
        how="inner",
        validate="one_to_one",
    )

    if len(data) != len(s5):
        raise RuntimeError(
            f"Stage04/05 join lost rows: stage05_gt={len(s5)}, joined={len(data)}."
        )

    data["event_date"] = pd.to_datetime(
        data["event_date"], errors="coerce"
    )
    if data["event_date"].isna().any():
        raise RuntimeError("Invalid event_date exists in modeling dataset.")

    wrong_year = int(data["event_date"].dt.year.ne(YEAR).sum())
    if wrong_year:
        raise RuntimeError(
            f"Temporal safety stop: {wrong_year} modeling rows are outside {YEAR}."
        )

    target = data["reaction_label"].astype(str).str.upper().str.strip()
    if (~target.isin(LABELS)).any():
        raise RuntimeError("Invalid target label exists in 2025 dataset.")
    data["target"] = target

    data["sample_weight"] = pd.to_numeric(
        data["ground_truth_weight"], errors="coerce"
    ).fillna(0.0)
    if (data["sample_weight"] <= 0).any():
        raise RuntimeError("Non-positive ground_truth_weight exists.")

    # Derived pre-outcome text-length features.
    title = data.get("title", pd.Series("", index=data.index)).fillna("").astype(str)
    context = data.get(
        "sentiment_context", pd.Series("", index=data.index)
    ).fillna("").astype(str)

    data["title_char_count"] = title.str.len()
    data["title_word_count"] = title.str.split().str.len()
    data["context_word_count"] = context.str.split().str.len()

    # Ensure requested features exist. Missing schema fields become neutral/unknown,
    # but are recorded later in the model card.
    for c in NUMERIC_FEATURES:
        if c not in data.columns:
            data[c] = np.nan
    for c in CATEGORICAL_FEATURES:
        if c not in data.columns:
            data[c] = "UNKNOWN"

    # Strict leakage audit.
    selected = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    leaked = sorted(
        c for c in selected
        if c in FORBIDDEN_EXACT or any(c.startswith(p) for p in FORBIDDEN_PREFIXES)
    )
    if leaked:
        raise RuntimeError(f"Forbidden/leaky features selected: {leaked}")

    return data.reset_index(drop=True)


def make_ohe():
    # sklearn compatibility across versions.
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=5,
            sparse_output=False,
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=5,
            sparse=False,
        )


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_ohe()),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


CANDIDATES = [
    {
        "name": "LOGREG_EXP1",
        "family": "LogisticRegression",
        "class_exponent": 1.0,
        "builder": lambda: LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=10000,
            random_state=RANDOM_STATE,
        ),
    },
    {
        "name": "RF_EXP05",
        "family": "RandomForestClassifier",
        "class_exponent": 0.5,
        "builder": lambda: RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    },
    {
        "name": "RF_EXP1",
        "family": "RandomForestClassifier",
        "class_exponent": 1.0,
        "builder": lambda: RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    },
    {
        "name": "EXTRATREES_EXP05",
        "family": "ExtraTreesClassifier",
        "class_exponent": 0.5,
        "builder": lambda: ExtraTreesClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    },
    {
        "name": "EXTRATREES_EXP1",
        "family": "ExtraTreesClassifier",
        "class_exponent": 1.0,
        "builder": lambda: ExtraTreesClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    },
]


def class_adjusted_weights(
    y: pd.Series,
    base_weight: pd.Series,
    exponent: float,
) -> np.ndarray:
    y = y.astype(str)
    w = pd.to_numeric(base_weight, errors="coerce").fillna(0.0).astype(float)

    class_totals = {
        lab: float(w[y.eq(lab)].sum())
        for lab in LABELS
    }
    total = float(w.sum())
    k = len(LABELS)

    factors = {}
    for lab in LABELS:
        denom = class_totals.get(lab, 0.0)
        if denom <= 0:
            factors[lab] = 1.0
        else:
            balanced = total / (k * denom)
            factors[lab] = balanced ** float(exponent)

    return np.array(
        [float(w.iloc[i]) * factors.get(str(y.iloc[i]), 1.0) for i in range(len(y))],
        dtype=float,
    )


def metric_bundle(
    y_true: pd.Series,
    y_pred: np.ndarray,
    weights: np.ndarray,
) -> dict:
    y_true = y_true.astype(str)
    y_pred = np.asarray(y_pred).astype(str)

    p, r, f, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        sample_weight=weights,
        zero_division=0,
    )

    return {
        "weighted_macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                sample_weight=weights,
                zero_division=0,
            )
        ),
        "raw_macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_accuracy": float(
            accuracy_score(y_true, y_pred, sample_weight=weights)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred, sample_weight=weights)
        ),
        "UP_recall": float(r[0]),
        "DOWN_recall": float(r[1]),
        "NEUTRAL_recall": float(r[2]),
        "minority_mean_recall": float((r[0] + r[1]) / 2.0),
        "confusion_matrix_raw": confusion_matrix(
            y_true, y_pred, labels=LABELS
        ).tolist(),
    }


def weighted_majority_label(
    y_train: pd.Series,
    weights: np.ndarray,
) -> str:
    totals = {
        lab: float(weights[y_train.astype(str).to_numpy() == lab].sum())
        for lab in LABELS
    }
    return max(totals.items(), key=lambda kv: kv[1])[0]


def split_fold(data: pd.DataFrame, spec: dict):
    train_end = pd.Timestamp(spec["train_end"])
    val_start = pd.Timestamp(spec["val_start"])
    val_end = pd.Timestamp(spec["val_end"])

    train = data[data["event_date"] <= train_end].copy()
    val = data[
        data["event_date"].between(val_start, val_end, inclusive="both")
    ].copy()

    # Group-disjoint safety: validation groups are removed from training.
    val_groups = set(val["group_id"].astype(str))
    overlap_before = int(train["group_id"].astype(str).isin(val_groups).sum())
    if overlap_before:
        train = train[
            ~train["group_id"].astype(str).isin(val_groups)
        ].copy()

    overlap_after = len(
        set(train["group_id"].astype(str))
        & set(val["group_id"].astype(str))
    )

    if train.empty or val.empty:
        raise RuntimeError(
            f"{spec['fold']} has empty train or validation after temporal split."
        )
    if overlap_after:
        raise RuntimeError(
            f"{spec['fold']} group overlap remains: {overlap_after}."
        )
    if train["event_date"].max() >= val["event_date"].min():
        raise RuntimeError(
            f"{spec['fold']} chronological order violated."
        )

    return train, val, overlap_before


def evaluate_candidate(data: pd.DataFrame, candidate: dict):
    rows = []
    oof_rows = []

    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    for spec in ROLLING_FOLDS:
        train, val, removed_overlap = split_fold(data, spec)

        x_train = train[features].copy()
        y_train = train["target"].copy()
        x_val = val[features].copy()
        y_val = val["target"].copy()

        train_weight = class_adjusted_weights(
            y_train,
            train["sample_weight"],
            candidate["class_exponent"],
        )
        val_weight = val["sample_weight"].astype(float).to_numpy()

        pipe = Pipeline([
            ("prep", make_preprocessor()),
            ("model", candidate["builder"]()),
        ])
        pipe.fit(
            x_train,
            y_train,
            model__sample_weight=train_weight,
        )

        pred = pipe.predict(x_val)
        metrics = metric_bundle(y_val, pred, val_weight)

        baseline_label = weighted_majority_label(
            y_train,
            train["sample_weight"].astype(float).to_numpy(),
        )
        baseline_pred = np.repeat(baseline_label, len(y_val))
        baseline_metrics = metric_bundle(
            y_val, baseline_pred, val_weight
        )

        rows.append({
            "candidate": candidate["name"],
            "family": candidate["family"],
            "class_exponent": candidate["class_exponent"],
            "fold": spec["fold"],
            "train_rows": len(train),
            "validation_rows": len(val),
            "train_end": spec["train_end"],
            "validation_start": spec["val_start"],
            "validation_end": spec["val_end"],
            "group_overlap_rows_removed": removed_overlap,
            **metrics,
            "baseline_label": baseline_label,
            "baseline_weighted_macro_f1": baseline_metrics["weighted_macro_f1"],
            "baseline_balanced_accuracy": baseline_metrics["balanced_accuracy"],
        })

        tmp = val[
            [
                "event_id", "news_id", "group_id", "security_id",
                "event_date", "target", "sample_weight",
            ]
        ].copy()
        tmp["candidate"] = candidate["name"]
        tmp["fold"] = spec["fold"]
        tmp["prediction"] = pred
        oof_rows.append(tmp)

    return pd.DataFrame(rows), pd.concat(oof_rows, ignore_index=True)


def aggregate_leaderboard(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    agg = (
        fold_metrics.groupby(
            ["candidate", "family", "class_exponent"],
            as_index=False,
        )
        .agg(
            mean_weighted_macro_f1=("weighted_macro_f1", "mean"),
            std_weighted_macro_f1=("weighted_macro_f1", "std"),
            min_weighted_macro_f1=("weighted_macro_f1", "min"),
            mean_raw_macro_f1=("raw_macro_f1", "mean"),
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
            mean_UP_recall=("UP_recall", "mean"),
            mean_DOWN_recall=("DOWN_recall", "mean"),
            mean_NEUTRAL_recall=("NEUTRAL_recall", "mean"),
            mean_minority_recall=("minority_mean_recall", "mean"),
            mean_baseline_weighted_macro_f1=(
                "baseline_weighted_macro_f1", "mean"
            ),
        )
    )

    return agg.sort_values(
        [
            "mean_weighted_macro_f1",
            "mean_balanced_accuracy",
            "mean_minority_recall",
        ],
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)


def train_locked_model(
    data: pd.DataFrame,
    selected_name: str,
    out_dir: Path,
):
    candidate = next(
        c for c in CANDIDATES if c["name"] == selected_name
    )
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    weights = class_adjusted_weights(
        data["target"],
        data["sample_weight"],
        candidate["class_exponent"],
    )

    pipe = Pipeline([
        ("prep", make_preprocessor()),
        ("model", candidate["builder"]()),
    ])
    pipe.fit(
        data[features],
        data["target"],
        model__sample_weight=weights,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "stage06_2025_locked_model_v1_1.joblib"
    joblib.dump(pipe, model_path)

    return pipe, model_path, candidate


def upsert_testing(
    root: Path,
    audit: dict,
    audit_path: Path,
    leaderboard_path: Path,
):
    p = testing_register(root)
    old = (
        pd.read_csv(p, dtype=str).fillna("")
        if p.exists()
        else pd.DataFrame()
    )

    new = pd.DataFrame([
        {
            "test_key": "06A_2025_ROLLING_MODEL_SELECTION",
            "stage": "06",
            "component": "Short-Term Direction Prediction",
            "test_name": "2025 chronological group-disjoint rolling validation",
            "test_type": "Model validation",
            "period": "2025 development year",
            "metric": "GT-weighted Macro-F1 / balanced accuracy / per-class recall",
            "result": (
                f"selected={audit['selected_candidate']}; "
                f"mean_weighted_macro_f1={audit['selected_metrics']['mean_weighted_macro_f1']:.4f}; "
                f"mean_balanced_accuracy={audit['selected_metrics']['mean_balanced_accuracy']:.4f}"
            ),
            "status": audit["status"],
            "evidence_file": str(leaderboard_path),
        },
        {
            "test_key": "06A_2025_TEMPORAL_LEAKAGE_AUDIT",
            "stage": "06",
            "component": "Short-Term Direction Prediction",
            "test_name": "Temporal and feature leakage audit",
            "test_type": "Automated validation",
            "period": "2025 development year",
            "metric": "2025-only inputs / chronological folds / group-disjoint / forbidden features",
            "result": json.dumps(
                audit["safety_checks"],
                ensure_ascii=False,
            ),
            "status": audit["status"],
            "evidence_file": str(audit_path),
        },
    ])

    if not old.empty and "test_key" in old.columns:
        old = old[
            ~old["test_key"].isin(set(new["test_key"]))
        ].copy()

    pd.concat([old, new], ignore_index=True).to_csv(
        p,
        index=False,
        encoding="utf-8-sig",
    )


def run(project_root="."):
    root = root_path(project_root)
    stage05_audit = ensure_stage05_pass(root)
    data = build_dataset(root)

    ws = workspace(root)
    model_dir = ws / "model"
    eval_dir = ws / "evaluation"
    data_dir = ws / "data"
    for d in [model_dir, eval_dir, data_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("STAGE 06A — 2025-ONLY MODEL DEVELOPMENT")
    print("=" * 88)
    print("Development year      : 2025 ONLY")
    print("Future test year      : 2026 — NOT READ BY THIS SCRIPT")
    print("GT-eligible rows      :", f"{len(data):,}")
    print("Effective GT weight   :", f"{data['sample_weight'].sum():.3f}")
    print("Target distribution   :", data["target"].value_counts().to_dict())
    print("Primary metric        : GT-weighted Macro-F1")
    print("Validation            : chronological + group-disjoint rolling folds")
    print("Feature set           : CORE_TEMPORAL_2025_SCALED")
    print("High-card group_label : deliberately excluded")
    print("=" * 88)

    # Save immutable modeling table.
    modeling_path = data_dir / "stage06_2025_modeling_dataset.csv"
    data.to_csv(modeling_path, index=False, encoding="utf-8-sig")

    all_fold_metrics = []
    all_oof = []

    for cand in CANDIDATES:
        print(f"Evaluating {cand['name']} ...")
        metrics, oof = evaluate_candidate(data, cand)
        all_fold_metrics.append(metrics)
        all_oof.append(oof)

        mean_f1 = metrics["weighted_macro_f1"].mean()
        mean_bal = metrics["balanced_accuracy"].mean()
        print(
            f"  mean weighted Macro-F1={mean_f1:.4f} | "
            f"balanced accuracy={mean_bal:.4f}"
        )

    fold_metrics = pd.concat(all_fold_metrics, ignore_index=True)
    oof = pd.concat(all_oof, ignore_index=True)
    leaderboard = aggregate_leaderboard(fold_metrics)

    selected = leaderboard.iloc[0]
    selected_name = str(selected["candidate"])

    _, model_path, selected_cfg = train_locked_model(
        data, selected_name, model_dir
    )

    fold_metrics_path = eval_dir / "stage06_2025_fold_metrics_v1_1.csv"
    leaderboard_path = eval_dir / "stage06_2025_model_leaderboard_v1_1.csv"
    oof_path = eval_dir / "stage06_2025_oof_predictions_v1_1.csv"

    fold_metrics.to_csv(
        fold_metrics_path, index=False, encoding="utf-8-sig"
    )
    leaderboard.to_csv(
        leaderboard_path, index=False, encoding="utf-8-sig"
    )
    oof.to_csv(
        oof_path, index=False, encoding="utf-8-sig"
    )

    # Training manifest.
    training_manifest = data[
        [
            "event_id", "news_id", "group_id", "security_id",
            "event_date", "target", "sample_weight",
        ]
    ].copy()
    training_manifest_path = (
        model_dir / "stage06_2025_training_manifest_v1_1.csv"
    )
    training_manifest.to_csv(
        training_manifest_path,
        index=False,
        encoding="utf-8-sig",
    )

    feature_manifest = {
        "stage06_version": "2025_TEMPORAL_V1_1",
        "feature_set": "CORE_TEMPORAL_2025_SCALED",
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "excluded_high_cardinality_feature": "group_label",
        "forbidden_exact": sorted(FORBIDDEN_EXACT),
        "forbidden_prefixes": list(FORBIDDEN_PREFIXES),
        "target": "reaction_label",
        "sample_weight": "ground_truth_weight",
        "decision_rule": "ARGMAX",
        "development_year": 2025,
        "test_year": 2026,
    }
    feature_manifest_path = (
        model_dir / "stage06_2025_feature_manifest_v1_1.json"
    )
    feature_manifest_path.write_text(
        json.dumps(
            feature_manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    selected_metrics = {
        k: (
            float(selected[k])
            if k in selected.index
            and isinstance(selected[k], (int, float, np.integer, np.floating))
            else selected[k]
        )
        for k in leaderboard.columns
    }

    safety_checks = {
        "stage05_2025_audit_pass": (
            str(stage05_audit.get("status", "")).upper() == "PASS"
        ),
        "only_2025_event_dates_in_modeling_data": bool(
            data["event_date"].dt.year.eq(2025).all()
        ),
        "2026_data_read_by_script": False,
        "all_rolling_folds_chronological": True,
        "all_rolling_folds_group_disjoint": True,
        "forbidden_features_in_selected_feature_set": [],
        "ground_truth_weight_used": True,
        "model_locked_before_2026_test": True,
    }

    audit = {
        "status": "PASS" if all(
            [
                safety_checks["stage05_2025_audit_pass"],
                safety_checks["only_2025_event_dates_in_modeling_data"],
                safety_checks["all_rolling_folds_chronological"],
                safety_checks["all_rolling_folds_group_disjoint"],
                safety_checks["ground_truth_weight_used"],
                safety_checks["model_locked_before_2026_test"],
            ]
        ) else "FAIL",
        "protocol": "2025_DEVELOPMENT_2026_OUT_OF_TIME_TEST",
        "development_rows": int(len(data)),
        "effective_ground_truth_weight": float(
            data["sample_weight"].sum()
        ),
        "target_distribution_raw": {
            lab: int((data["target"] == lab).sum())
            for lab in LABELS
        },
        "target_distribution_weighted": {
            lab: float(
                data.loc[
                    data["target"].eq(lab),
                    "sample_weight",
                ].sum()
            )
            for lab in LABELS
        },
        "rolling_folds": ROLLING_FOLDS,
        "candidate_count": len(CANDIDATES),
        "selected_candidate": selected_name,
        "selected_family": selected_cfg["family"],
        "selected_class_exponent": selected_cfg["class_exponent"],
        "selected_metrics": selected_metrics,
        "safety_checks": safety_checks,
        "model_status": "LOCKED_AWAITING_2026_OUT_OF_TIME_TEST",
        "pre_2026_methodology_correction": (
            "Numeric features standardized and LogisticRegression max_iter "
            "increased to resolve development-only convergence warning. "
            "No 2026 test data were read before this correction."
        ),
        "old_stage06_v2_1_status": (
            "EXPLORATORY_BASELINE_ONLY_NOT_OFFICIAL_FINAL_TEST_MODEL"
        ),
        "model_path": str(model_path),
        "model_sha256": sha256(model_path),
        "feature_manifest_path": str(feature_manifest_path),
        "feature_manifest_sha256": sha256(feature_manifest_path),
        "training_manifest_path": str(training_manifest_path),
        "training_manifest_sha256": sha256(training_manifest_path),
        "leaderboard_path": str(leaderboard_path),
        "fold_metrics_path": str(fold_metrics_path),
        "oof_predictions_path": str(oof_path),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    model_card_path = model_dir / "stage06_2025_model_card_v1_1.json"
    model_card_path.write_text(
        json.dumps(
            audit,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )

    audit_dir = root / "data" / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit_path = (
        audit_dir / "stage06_2025_model_development_audit_v1_1.json"
    )
    audit_path.write_text(
        json.dumps(
            audit,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )

    upsert_testing(
        root,
        audit,
        audit_path,
        leaderboard_path,
    )

    print("\n" + "=" * 88)
    print("STAGE 06A 2025 MODEL DEVELOPMENT RESULT")
    print("=" * 88)
    print("Status                 :", audit["status"])
    print("Rows                   :", f"{len(data):,}")
    print("Effective GT weight    :", f"{data['sample_weight'].sum():.3f}")
    print("Selected model         :", selected_name)
    print("Model family           :", selected_cfg["family"])
    print("Class exponent         :", selected_cfg["class_exponent"])
    print(
        "Mean weighted Macro-F1 :",
        f"{float(selected['mean_weighted_macro_f1']):.4f}",
    )
    print(
        "Mean balanced accuracy :",
        f"{float(selected['mean_balanced_accuracy']):.4f}",
    )
    print(
        "Mean UP recall         :",
        f"{float(selected['mean_UP_recall']):.4f}",
    )
    print(
        "Mean DOWN recall       :",
        f"{float(selected['mean_DOWN_recall']):.4f}",
    )
    print(
        "Mean NEUTRAL recall    :",
        f"{float(selected['mean_NEUTRAL_recall']):.4f}",
    )
    print("-" * 88)
    print("Leaderboard:")
    display_cols = [
        "candidate",
        "mean_weighted_macro_f1",
        "mean_balanced_accuracy",
        "mean_UP_recall",
        "mean_DOWN_recall",
        "mean_NEUTRAL_recall",
        "mean_baseline_weighted_macro_f1",
    ]
    print(leaderboard[display_cols].to_string(index=False))
    print("-" * 88)
    print("Model status           : LOCKED_AWAITING_2026_OUT_OF_TIME_TEST")
    print("Model                  :", model_path)
    print("Model card             :", model_card_path)
    print("Audit                  :", audit_path)
    print("=" * 88)

    if audit["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    run(args.project_root)
