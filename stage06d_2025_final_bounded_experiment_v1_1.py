
"""
Stage 06D — FINAL 2025-Only Bounded Model Experiment v1.1
=======================================================

FINAL development experiment before the one-shot 2026 out-of-time test.

Purpose
-------
Earlier Stage06 experiments showed a persistent trade-off:

- ExtraTrees baseline:
    better overall balance / NEUTRAL handling,
    but modest UP/DOWN recall.

- Logistic Regression:
    much stronger UP/DOWN recall,
    but lower overall Macro-F1.

- Stage06B/06C:
    class weighting and probability calibration alone could not resolve
    the trade-off without over-favoring NEUTRAL or sacrificing Macro-F1.

Stage06D therefore evaluates ONLY two final alternative directions:

A. XGBoost multiclass classifier
B. Heterogeneous ExtraTrees + Logistic Regression soft-voting ensemble

NO additional model families, no large grid search, no 2026 access.

---------------------------------------------------------------------------
FIXED VALIDATION PROTOCOL
---------------------------------------------------------------------------
Development year: 2025 only

F1: train <= 2025-04-30, validate 2025-05-01 -> 2025-06-30
F2: train <= 2025-06-30, validate 2025-07-01 -> 2025-08-31
F3: train <= 2025-08-31, validate 2025-09-01 -> 2025-10-31
F4: train <= 2025-10-31, validate 2025-11-01 -> 2025-12-31

Every fold is chronological and group-disjoint.

---------------------------------------------------------------------------
WEIGHTING RULE
---------------------------------------------------------------------------
Stage05 ground_truth_weight is ALWAYS preserved.

Training:
    final_training_weight =
        ground_truth_weight * optional_class_balance_factor

Validation/evaluation:
    metrics use ground_truth_weight ONLY.

This is important:
ground_truth_weight corrects shared same-stock/same-day market events and is
part of the evaluation methodology. The extra class-balance factor is used
only during model fitting.

---------------------------------------------------------------------------
XGBOOST CANDIDATES
---------------------------------------------------------------------------
Fixed hyperparameters; only two predeclared training-weight variants:

1. XGB_GT_ONLY
2. XGB_CUSTOM_EXP075

No scale_pos_weight is used because this is a 3-class task.

---------------------------------------------------------------------------
ENSEMBLE CANDIDATES
---------------------------------------------------------------------------
Both component models use their fixed Stage06A-style training configuration:

ExtraTrees:
    300 trees
    min_samples_leaf=3
    max_features="sqrt"
    custom class exponent = 1.0

Logistic Regression:
    standardized features
    C=1.0
    max_iter=10000
    custom class exponent = 1.0

Soft-voting probabilities:

    P_final = alpha * P_ET + (1-alpha) * P_LR

Fixed alpha candidates:
    0.80 ET + 0.20 LR
    0.70 ET + 0.30 LR
    0.60 ET + 0.40 LR

No Platt scaling and no additional probability calibration are introduced.

---------------------------------------------------------------------------
FINAL ADOPTION RULE
---------------------------------------------------------------------------
Candidate is eligible only if rolling-mean:

    GT-weighted Macro-F1 >= 0.390
    Balanced Accuracy    >= 0.430
    Directional Mean Recall >= 0.350

where:

    Directional Mean Recall = (UP Recall + DOWN Recall) / 2

UP/DOWN Precision, Recall and F1 are still reported.

If multiple candidates pass:
    1. highest GT-weighted Macro-F1
    2. highest Directional Mean Recall
    3. highest Balanced Accuracy

If no 06D candidate passes:
    retain Stage06A v1.1 ExtraTrees baseline.

AFTER THIS SCRIPT:
    STOP ALL 2025 TUNING.
    LOCK MODEL.
    RUN 2026 OUT-OF-TIME TEST ONCE.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# XGBOOST PRE-FLIGHT
# ---------------------------------------------------------------------------
try:
    import xgboost as xgb
except ImportError as exc:
    raise SystemExit(
        "\nXGBoost is not installed in this Python environment.\n\n"
        "Install it first with ONE of these commands:\n"
        "  conda install -c conda-forge xgboost\n"
        "or\n"
        "  pip install xgboost\n\n"
        "Then verify:\n"
        "  python -c \"import xgboost; print(xgboost.__version__)\"\n\n"
        "No Stage06D model training was started and no 2026 data were read."
    ) from exc


YEAR = 2025
FUTURE_TEST_YEAR = 2026
RANDOM_STATE = 606
LABELS = ["UP", "DOWN", "NEUTRAL"]

# XGBoost sklearn wrapper (including v3.2.x) requires multiclass targets to be
# consecutive integers 0..K-1. Keep the rest of Stage06 in semantic labels.
XGB_LABEL_TO_INT = {
    "UP": 0,
    "DOWN": 1,
    "NEUTRAL": 2,
}
XGB_INT_TO_LABEL = {
    value: key
    for key, value in XGB_LABEL_TO_INT.items()
}

# Final adoption criteria.
MIN_WEIGHTED_MACRO_F1 = 0.390
MIN_BALANCED_ACCURACY = 0.430
MIN_DIRECTIONAL_MEAN_RECALL = 0.350

ROLLING_FOLDS = [
    {
        "fold": "F1",
        "train_end": "2025-04-30",
        "val_start": "2025-05-01",
        "val_end": "2025-06-30",
    },
    {
        "fold": "F2",
        "train_end": "2025-06-30",
        "val_start": "2025-07-01",
        "val_end": "2025-08-31",
    },
    {
        "fold": "F3",
        "train_end": "2025-08-31",
        "val_start": "2025-09-01",
        "val_end": "2025-10-31",
    },
    {
        "fold": "F4",
        "train_end": "2025-10-31",
        "val_start": "2025-11-01",
        "val_end": "2025-12-31",
    },
]


# ---------------------------------------------------------------------------
# FEATURE SET
# Same conceptual feature family used in Stage06B/06C.
# ---------------------------------------------------------------------------
BASE_NUMERIC_FEATURES = [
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

DERIVED_NUMERIC_FEATURES = [
    "finbert_direction_margin",
    "finbert_direction_strength",
    "finbert_top_probability",
    "finbert_entropy",
    "neutral_vs_direction_margin",
    "sentiment_x_confidence",
    "absolute_sentiment_x_confidence",
    "rule_direction_margin",
    "rule_direction_strength",
    "rule_score_x_confidence",
    "match_x_sentiment_confidence",
    "direction_strength_x_match",
    "publication_hour_local",
    "publication_weekday",
    "publication_month",
    "strong_positive_override_flag",
    "strong_negative_override_flag",
    "mixed_event_flag",
    "unsupported_negative_neutral_flag",
    "positive_recovery_flag",
]

NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + DERIVED_NUMERIC_FEATURES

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


# ---------------------------------------------------------------------------
# FIXED 06D SEARCH SPACE
# ---------------------------------------------------------------------------
XGB_CANDIDATES = [
    {
        "name": "XGB_GT_ONLY",
        "class_exponent": None,
    },
    {
        "name": "XGB_CUSTOM_EXP075",
        "class_exponent": 0.75,
    },
]

ENSEMBLE_CANDIDATES = [
    {
        "name": "ENSEMBLE_ET80_LR20",
        "et_alpha": 0.80,
    },
    {
        "name": "ENSEMBLE_ET70_LR30",
        "et_alpha": 0.70,
    },
    {
        "name": "ENSEMBLE_ET60_LR40",
        "et_alpha": 0.60,
    },
]


# ---------------------------------------------------------------------------
# PATHS / UTILITIES
# ---------------------------------------------------------------------------
def root_path(value=".") -> Path:
    return Path(value).resolve()


def stage06_ws(root: Path) -> Path:
    return root / "historical_workspaces" / "stage06_2025"


def modeling_path(root: Path) -> Path:
    return (
        stage06_ws(root)
        / "data"
        / "stage06_2025_modeling_dataset.csv"
    )


def baseline_audit_path(root: Path) -> Path:
    return (
        root
        / "data"
        / "audit"
        / "stage06_2025_model_development_audit_v1_1.json"
    )


def stage06c_audit_path(root: Path) -> Path:
    return (
        root
        / "data"
        / "audit"
        / "stage06_2025_direction_balanced_audit_v1.json"
    )


def testing_register_path(root: Path) -> Path:
    return root / "data" / "audit" / "testing_register.csv"


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_col(
    df: pd.DataFrame,
    col: str,
    default="",
) -> pd.Series:
    if col in df.columns:
        return df[col]
    return pd.Series(default, index=df.index)


def numeric(
    series: pd.Series,
    default=None,
) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce")
    if default is not None:
        out = out.fillna(default)
    return out


# ---------------------------------------------------------------------------
# PREREQUISITE / TEMPORAL SAFETY
# ---------------------------------------------------------------------------
def ensure_prerequisites(root: Path) -> Tuple[dict, dict]:
    baseline = load_json(baseline_audit_path(root))

    if str(baseline.get("status", "")).upper() != "PASS":
        raise RuntimeError("Stage06A v1.1 audit is not PASS.")

    base_safety = baseline.get("safety_checks", {})
    if base_safety.get("2026_data_read_by_script") is not False:
        raise RuntimeError(
            "Stage06A audit does not confirm 2026 remained unread."
        )

    c_audit = load_json(stage06c_audit_path(root))

    if str(c_audit.get("status", "")).upper() != "PASS":
        raise RuntimeError("Stage06C audit is not PASS.")

    c_safety = c_audit.get("safety_checks", {})
    if c_safety.get("2026_data_read_by_script") is not False:
        raise RuntimeError(
            "Stage06C audit does not confirm 2026 remained unread."
        )

    expected_decision = "KEEP_STAGE06A_V1_1_BASELINE"
    if c_audit.get("adoption_decision") != expected_decision:
        raise RuntimeError(
            "Stage06C did not retain the expected Stage06A baseline. "
            "Review Stage06C before running final Stage06D."
        )

    return baseline, c_audit


# ---------------------------------------------------------------------------
# DERIVED FEATURES
# ---------------------------------------------------------------------------
def add_derived_features(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()

    pos = numeric(safe_col(d, "positive_prob", np.nan))
    neg = numeric(safe_col(d, "negative_prob", np.nan))
    neu = numeric(safe_col(d, "neutral_prob", np.nan))

    sentiment = numeric(
        safe_col(d, "sentiment_score_v2", np.nan)
    )
    confidence = numeric(
        safe_col(d, "sentiment_confidence_v2", np.nan)
    )

    rule_pos = numeric(
        safe_col(d, "rule_positive_strength", 0),
        default=0,
    )
    rule_neg = numeric(
        safe_col(d, "rule_negative_strength", 0),
        default=0,
    )
    rule_score = numeric(
        safe_col(d, "rule_score", 0),
        default=0,
    )
    match_score = numeric(
        safe_col(d, "match_score", np.nan)
    )

    d["finbert_direction_margin"] = pos - neg
    d["finbert_direction_strength"] = (pos - neg).abs()

    d["finbert_top_probability"] = pd.concat(
        [pos, neg, neu],
        axis=1,
    ).max(axis=1)

    d["neutral_vs_direction_margin"] = (
        neu - pd.concat([pos, neg], axis=1).max(axis=1)
    )

    probs = np.column_stack([
        pos.fillna(0).to_numpy(float),
        neg.fillna(0).to_numpy(float),
        neu.fillna(0).to_numpy(float),
    ])
    probs = np.clip(probs, 1e-12, 1.0)

    d["finbert_entropy"] = (
        -(probs * np.log(probs)).sum(axis=1)
        / math.log(3.0)
    )

    d["sentiment_x_confidence"] = (
        sentiment * confidence
    )
    d["absolute_sentiment_x_confidence"] = (
        sentiment.abs() * confidence
    )

    d["rule_direction_margin"] = (
        rule_pos - rule_neg
    )
    d["rule_direction_strength"] = (
        rule_pos - rule_neg
    ).abs()
    d["rule_score_x_confidence"] = (
        rule_score * confidence
    )

    d["match_x_sentiment_confidence"] = (
        match_score * confidence
    )
    d["direction_strength_x_match"] = (
        d["finbert_direction_strength"] * match_score
    )

    publication = pd.to_datetime(
        safe_col(d, "published_datetime", ""),
        errors="coerce",
        utc=True,
    )

    try:
        local = publication.dt.tz_convert(
            "Asia/Kuala_Lumpur"
        )
    except Exception:
        local = publication

    d["publication_hour_local"] = local.dt.hour
    d["publication_weekday"] = local.dt.weekday
    d["publication_month"] = local.dt.month

    decision = (
        safe_col(d, "decision_source", "")
        .astype(str)
        .str.upper()
    )

    d["strong_positive_override_flag"] = decision.eq(
        "STRONG_POSITIVE_EVENT_OVERRIDE"
    ).astype(int)

    d["strong_negative_override_flag"] = decision.eq(
        "STRONG_NEGATIVE_EVENT_OVERRIDE"
    ).astype(int)

    d["mixed_event_flag"] = decision.eq(
        "MIXED_EVENT_RULE"
    ).astype(int)

    d["unsupported_negative_neutral_flag"] = decision.eq(
        "UNSUPPORTED_NEGATIVE_TO_NEUTRAL"
    ).astype(int)

    d["positive_recovery_flag"] = decision.eq(
        "POSITIVE_EVENT_RECOVERY"
    ).astype(int)

    return d


def load_modeling_data(root: Path) -> pd.DataFrame:
    p = modeling_path(root)

    if not p.exists():
        raise FileNotFoundError(p)

    d = pd.read_csv(p, dtype=str).fillna("")

    required = {
        "event_id",
        "news_id",
        "group_id",
        "security_id",
        "event_date",
        "target",
        "sample_weight",
    }

    missing = sorted(required - set(d.columns))
    if missing:
        raise RuntimeError(
            "Stage06 modeling dataset missing: "
            + ", ".join(missing)
        )

    d["event_date"] = pd.to_datetime(
        d["event_date"],
        errors="coerce",
    )

    if d["event_date"].isna().any():
        raise RuntimeError(
            "Invalid event_date exists in modeling data."
        )

    if not d["event_date"].dt.year.eq(YEAR).all():
        raise RuntimeError(
            "TEMPORAL SAFETY STOP: non-2025 event rows exist."
        )

    d["target"] = (
        d["target"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    if (~d["target"].isin(LABELS)).any():
        raise RuntimeError(
            "Invalid target labels exist."
        )

    d["sample_weight"] = pd.to_numeric(
        d["sample_weight"],
        errors="coerce",
    ).fillna(0.0)

    if (d["sample_weight"] <= 0).any():
        raise RuntimeError(
            "Non-positive ground_truth/sample weights exist."
        )

    d = add_derived_features(d)

    for c in NUMERIC_FEATURES:
        if c not in d.columns:
            d[c] = np.nan

    for c in CATEGORICAL_FEATURES:
        if c not in d.columns:
            d[c] = "UNKNOWN"

    selected = set(
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    )

    leaked = sorted(
        c
        for c in selected
        if c in FORBIDDEN_EXACT
        or any(
            c.startswith(prefix)
            for prefix in FORBIDDEN_PREFIXES
        )
    )

    if leaked:
        raise RuntimeError(
            f"Leakage/forbidden features selected: {leaked}"
        )

    return d.reset_index(drop=True)


# ---------------------------------------------------------------------------
# PREPROCESSING
# ---------------------------------------------------------------------------
def make_ohe():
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
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        ("onehot", make_ohe()),
    ])

    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])


# ---------------------------------------------------------------------------
# TRAINING WEIGHTS
# ---------------------------------------------------------------------------
def custom_class_adjusted_weights(
    y: pd.Series,
    gt_weight: pd.Series,
    exponent: float,
) -> np.ndarray:
    y = (
        y.astype(str)
        .reset_index(drop=True)
    )

    gt = (
        pd.to_numeric(
            gt_weight,
            errors="coerce",
        )
        .fillna(0.0)
        .astype(float)
        .reset_index(drop=True)
    )

    weighted_class_totals = {
        label: float(
            gt[y.eq(label)].sum()
        )
        for label in LABELS
    }

    total = float(gt.sum())

    factors: Dict[str, float] = {}

    for label in LABELS:
        denom = weighted_class_totals.get(
            label,
            0.0,
        )

        if denom <= 0:
            factors[label] = 1.0
        else:
            balanced = (
                total
                / (len(LABELS) * denom)
            )
            factors[label] = (
                balanced ** float(exponent)
            )

    return np.array(
        [
            float(gt.iloc[i])
            * factors[str(y.iloc[i])]
            for i in range(len(y))
        ],
        dtype=float,
    )


# ---------------------------------------------------------------------------
# MODELS
# ---------------------------------------------------------------------------
def build_extra_trees() -> Pipeline:
    return Pipeline([
        ("prep", make_preprocessor()),
        (
            "model",
            ExtraTreesClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=3,
                max_features="sqrt",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ])


def build_logistic() -> Pipeline:
    return Pipeline([
        ("prep", make_preprocessor()),
        (
            "model",
            LogisticRegression(
                C=1.0,
                solver="lbfgs",
                max_iter=10000,
                random_state=RANDOM_STATE,
            ),
        ),
    ])


def build_xgboost() -> Pipeline:
    # Fixed bounded 06D XGBoost configuration.
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        min_child_weight=3,
        subsample=0.80,
        colsample_bytree=0.80,
        reg_alpha=0.0,
        reg_lambda=1.0,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )

    return Pipeline([
        ("prep", make_preprocessor()),
        ("model", model),
    ])


# ---------------------------------------------------------------------------
# SPLITS
# ---------------------------------------------------------------------------
def split_fold(
    data: pd.DataFrame,
    spec: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    train_end = pd.Timestamp(
        spec["train_end"]
    )
    val_start = pd.Timestamp(
        spec["val_start"]
    )
    val_end = pd.Timestamp(
        spec["val_end"]
    )

    train = data[
        data["event_date"] <= train_end
    ].copy()

    val = data[
        data["event_date"].between(
            val_start,
            val_end,
            inclusive="both",
        )
    ].copy()

    val_groups = set(
        val["group_id"].astype(str)
    )

    overlap_rows = int(
        train["group_id"]
        .astype(str)
        .isin(val_groups)
        .sum()
    )

    if overlap_rows:
        train = train[
            ~train["group_id"]
            .astype(str)
            .isin(val_groups)
        ].copy()

    overlap_after = (
        set(train["group_id"].astype(str))
        & set(val["group_id"].astype(str))
    )

    if overlap_after:
        raise RuntimeError(
            f"{spec['fold']} group-disjoint safety failed."
        )

    if train.empty or val.empty:
        raise RuntimeError(
            f"{spec['fold']} has empty train or validation."
        )

    if (
        train["event_date"].max()
        >= val["event_date"].min()
    ):
        raise RuntimeError(
            f"{spec['fold']} chronological safety failed."
        )

    return train, val, overlap_rows


# ---------------------------------------------------------------------------
# XGBOOST LABEL ENCODING
# ---------------------------------------------------------------------------
def encode_xgb_target(y: pd.Series) -> np.ndarray:
    encoded = (
        y.astype(str)
        .str.upper()
        .str.strip()
        .map(XGB_LABEL_TO_INT)
    )

    if encoded.isna().any():
        bad = sorted(
            y[encoded.isna()]
            .astype(str)
            .unique()
            .tolist()
        )
        raise RuntimeError(
            f"Unknown XGBoost target label(s): {bad}"
        )

    return encoded.astype(int).to_numpy()


def align_xgb_probabilities(
    probabilities: np.ndarray,
    classes: np.ndarray,
) -> np.ndarray:
    """Return XGBoost probabilities in semantic order [UP, DOWN, NEUTRAL]."""
    classes = np.asarray(classes).astype(int)
    aligned = np.zeros(
        (len(probabilities), len(LABELS)),
        dtype=float,
    )
    class_to_col = {
        int(cls): idx
        for idx, cls in enumerate(classes)
    }
    for semantic_index, label in enumerate(LABELS):
        encoded_class = XGB_LABEL_TO_INT[label]
        source_col = class_to_col.get(encoded_class)
        if source_col is None:
            raise RuntimeError(
                f"XGBoost did not expose encoded class {encoded_class} "
                f"for semantic label {label}. Available classes={classes.tolist()}"
            )
        aligned[:, semantic_index] = probabilities[:, source_col]
    row_sum = aligned.sum(axis=1)
    if np.any(row_sum <= 0):
        raise RuntimeError(
            "Invalid XGBoost probability row with non-positive sum."
        )
    return aligned / row_sum[:, None]


# ---------------------------------------------------------------------------
# PROBABILITY ALIGNMENT
# ---------------------------------------------------------------------------
def align_probabilities(
    probabilities: np.ndarray,
    classes: np.ndarray,
) -> np.ndarray:
    """
    Return probability matrix in fixed LABELS order:
        [UP, DOWN, NEUTRAL]
    """
    classes = np.asarray(classes).astype(str)

    aligned = np.zeros(
        (len(probabilities), len(LABELS)),
        dtype=float,
    )

    class_to_index = {
        label: idx
        for idx, label in enumerate(classes)
    }

    for j, label in enumerate(LABELS):
        source_idx = class_to_index.get(label)

        if source_idx is None:
            raise RuntimeError(
                f"Model did not expose class {label}. "
                f"Available classes={classes.tolist()}"
            )

        aligned[:, j] = probabilities[:, source_idx]

    # Defensive normalization.
    row_sum = aligned.sum(axis=1)

    if np.any(row_sum <= 0):
        raise RuntimeError(
            "Invalid probability row with non-positive sum."
        )

    aligned = aligned / row_sum[:, None]
    return aligned


def predictions_from_aligned_prob(
    probabilities: np.ndarray,
) -> np.ndarray:
    idx = np.argmax(probabilities, axis=1)
    label_array = np.asarray(LABELS)
    return label_array[idx]


# ---------------------------------------------------------------------------
# METRICS
# ---------------------------------------------------------------------------
def metric_bundle(
    y_true: pd.Series,
    y_pred: np.ndarray,
    gt_weights: np.ndarray,
) -> dict:
    yt = y_true.astype(str).to_numpy()
    yp = np.asarray(y_pred).astype(str)

    precision, recall, per_class_f1, _ = (
        precision_recall_fscore_support(
            yt,
            yp,
            labels=LABELS,
            sample_weight=gt_weights,
            zero_division=0,
        )
    )

    return {
        "weighted_macro_f1": float(
            f1_score(
                yt,
                yp,
                labels=LABELS,
                average="macro",
                sample_weight=gt_weights,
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
        "weighted_accuracy": float(
            accuracy_score(
                yt,
                yp,
                sample_weight=gt_weights,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                yt,
                yp,
                sample_weight=gt_weights,
            )
        ),

        "UP_precision": float(precision[0]),
        "UP_recall": float(recall[0]),
        "UP_f1": float(per_class_f1[0]),

        "DOWN_precision": float(precision[1]),
        "DOWN_recall": float(recall[1]),
        "DOWN_f1": float(per_class_f1[1]),

        "NEUTRAL_precision": float(precision[2]),
        "NEUTRAL_recall": float(recall[2]),
        "NEUTRAL_f1": float(per_class_f1[2]),

        "directional_mean_recall": float(
            (recall[0] + recall[1]) / 2.0
        ),

        "confusion_matrix_raw": confusion_matrix(
            yt,
            yp,
            labels=LABELS,
        ).tolist(),
    }


# ---------------------------------------------------------------------------
# XGBOOST EVALUATION
# ---------------------------------------------------------------------------
def evaluate_xgboost(
    data: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    features = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
    )

    metric_rows: List[dict] = []
    oof_rows: List[pd.DataFrame] = []

    for candidate in XGB_CANDIDATES:
        print(
            "\nXGBoost candidate:",
            candidate["name"],
        )

        for spec in ROLLING_FOLDS:
            train, val, overlap_removed = split_fold(
                data,
                spec,
            )

            pipe = build_xgboost()

            if candidate["class_exponent"] is None:
                train_weight = (
                    train["sample_weight"]
                    .astype(float)
                    .to_numpy()
                )
            else:
                train_weight = (
                    custom_class_adjusted_weights(
                        train["target"],
                        train["sample_weight"],
                        float(
                            candidate["class_exponent"]
                        ),
                    )
                )

            # XGBoost v3.x sklearn wrapper requires integer multiclass labels.
            y_train_xgb = encode_xgb_target(
                train["target"]
            )

            pipe.fit(
                train[features],
                y_train_xgb,
                model__sample_weight=train_weight,
            )

            raw_prob = pipe.predict_proba(
                val[features]
            )
            classes = (
                pipe
                .named_steps["model"]
                .classes_
            )

            prob = align_xgb_probabilities(
                raw_prob,
                classes,
            )
            pred = predictions_from_aligned_prob(
                prob
            )

            # Evaluation uses GT weight only.
            val_gt_weight = (
                val["sample_weight"]
                .astype(float)
                .to_numpy()
            )

            metrics = metric_bundle(
                val["target"],
                pred,
                val_gt_weight,
            )

            metric_rows.append({
                "candidate": candidate["name"],
                "family": "XGBoost",
                "fold": spec["fold"],
                "class_exponent": (
                    candidate["class_exponent"]
                ),
                "train_rows": len(train),
                "validation_rows": len(val),
                "group_overlap_rows_removed": (
                    overlap_removed
                ),
                "train_end": spec["train_end"],
                "validation_start": (
                    spec["val_start"]
                ),
                "validation_end": (
                    spec["val_end"]
                ),
                **metrics,
            })

            tmp = val[
                [
                    "event_id",
                    "news_id",
                    "group_id",
                    "security_id",
                    "event_date",
                    "target",
                    "sample_weight",
                ]
            ].copy()

            tmp["candidate"] = (
                candidate["name"]
            )
            tmp["fold"] = spec["fold"]
            tmp["prediction"] = pred
            tmp["prob_UP"] = prob[:, 0]
            tmp["prob_DOWN"] = prob[:, 1]
            tmp["prob_NEUTRAL"] = prob[:, 2]

            oof_rows.append(tmp)

            print(
                f"  {spec['fold']} complete | "
                f"train={len(train):,}, "
                f"val={len(val):,} | "
                f"F1={metrics['weighted_macro_f1']:.4f} | "
                f"DirR={metrics['directional_mean_recall']:.4f}"
            )

    return (
        pd.DataFrame(metric_rows),
        pd.concat(
            oof_rows,
            ignore_index=True,
        ),
    )


# ---------------------------------------------------------------------------
# ET + LR ENSEMBLE EVALUATION
# ---------------------------------------------------------------------------
def evaluate_ensemble(
    data: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    features = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
    )

    metric_rows: List[dict] = []
    oof_rows: List[pd.DataFrame] = []

    print(
        "\nExtraTrees + Logistic ensemble"
    )

    for spec in ROLLING_FOLDS:
        train, val, overlap_removed = split_fold(
            data,
            spec,
        )

        # Both component models use the fixed Stage06A-style EXP1.0
        # training weighting. GT weight is always preserved.
        train_weight = (
            custom_class_adjusted_weights(
                train["target"],
                train["sample_weight"],
                exponent=1.0,
            )
        )

        et = build_extra_trees()
        lr = build_logistic()

        et.fit(
            train[features],
            train["target"],
            model__sample_weight=train_weight,
        )

        lr.fit(
            train[features],
            train["target"],
            model__sample_weight=train_weight,
        )

        et_prob = align_probabilities(
            et.predict_proba(
                val[features]
            ),
            et.named_steps["model"].classes_,
        )

        lr_prob = align_probabilities(
            lr.predict_proba(
                val[features]
            ),
            lr.named_steps["model"].classes_,
        )

        # Evaluation uses original Stage05 GT weights only.
        val_gt_weight = (
            val["sample_weight"]
            .astype(float)
            .to_numpy()
        )

        for candidate in ENSEMBLE_CANDIDATES:
            alpha = float(
                candidate["et_alpha"]
            )

            ensemble_prob = (
                alpha * et_prob
                + (1.0 - alpha) * lr_prob
            )

            ensemble_prob = (
                ensemble_prob
                / ensemble_prob.sum(
                    axis=1,
                    keepdims=True,
                )
            )

            pred = predictions_from_aligned_prob(
                ensemble_prob
            )

            metrics = metric_bundle(
                val["target"],
                pred,
                val_gt_weight,
            )

            metric_rows.append({
                "candidate": candidate["name"],
                "family": "ET_LR_Ensemble",
                "fold": spec["fold"],
                "et_alpha": alpha,
                "lr_alpha": 1.0 - alpha,
                "train_rows": len(train),
                "validation_rows": len(val),
                "group_overlap_rows_removed": (
                    overlap_removed
                ),
                "train_end": spec["train_end"],
                "validation_start": (
                    spec["val_start"]
                ),
                "validation_end": (
                    spec["val_end"]
                ),
                **metrics,
            })

            tmp = val[
                [
                    "event_id",
                    "news_id",
                    "group_id",
                    "security_id",
                    "event_date",
                    "target",
                    "sample_weight",
                ]
            ].copy()

            tmp["candidate"] = (
                candidate["name"]
            )
            tmp["fold"] = spec["fold"]
            tmp["prediction"] = pred
            tmp["prob_UP"] = (
                ensemble_prob[:, 0]
            )
            tmp["prob_DOWN"] = (
                ensemble_prob[:, 1]
            )
            tmp["prob_NEUTRAL"] = (
                ensemble_prob[:, 2]
            )

            oof_rows.append(tmp)

        print(
            f"  {spec['fold']} complete | "
            f"train={len(train):,}, "
            f"val={len(val):,}"
        )

    return (
        pd.DataFrame(metric_rows),
        pd.concat(
            oof_rows,
            ignore_index=True,
        ),
    )


# ---------------------------------------------------------------------------
# LEADERBOARD
# ---------------------------------------------------------------------------
def aggregate_candidate_metrics(
    fold_metrics: pd.DataFrame,
) -> pd.DataFrame:
    leaderboard = (
        fold_metrics
        .groupby(
            ["candidate", "family"],
            as_index=False,
        )
        .agg(
            mean_weighted_macro_f1=(
                "weighted_macro_f1",
                "mean",
            ),
            std_weighted_macro_f1=(
                "weighted_macro_f1",
                "std",
            ),
            min_weighted_macro_f1=(
                "weighted_macro_f1",
                "min",
            ),
            mean_raw_macro_f1=(
                "raw_macro_f1",
                "mean",
            ),
            mean_balanced_accuracy=(
                "balanced_accuracy",
                "mean",
            ),
            mean_UP_precision=(
                "UP_precision",
                "mean",
            ),
            mean_UP_recall=(
                "UP_recall",
                "mean",
            ),
            mean_UP_f1=(
                "UP_f1",
                "mean",
            ),
            mean_DOWN_precision=(
                "DOWN_precision",
                "mean",
            ),
            mean_DOWN_recall=(
                "DOWN_recall",
                "mean",
            ),
            mean_DOWN_f1=(
                "DOWN_f1",
                "mean",
            ),
            mean_NEUTRAL_precision=(
                "NEUTRAL_precision",
                "mean",
            ),
            mean_NEUTRAL_recall=(
                "NEUTRAL_recall",
                "mean",
            ),
            mean_NEUTRAL_f1=(
                "NEUTRAL_f1",
                "mean",
            ),
            mean_directional_recall=(
                "directional_mean_recall",
                "mean",
            ),
        )
    )

    leaderboard["pass_macro_f1"] = (
        leaderboard["mean_weighted_macro_f1"]
        >= MIN_WEIGHTED_MACRO_F1
    )

    leaderboard["pass_balanced_accuracy"] = (
        leaderboard["mean_balanced_accuracy"]
        >= MIN_BALANCED_ACCURACY
    )

    leaderboard["pass_directional_recall"] = (
        leaderboard["mean_directional_recall"]
        >= MIN_DIRECTIONAL_MEAN_RECALL
    )

    leaderboard["eligible_for_adoption"] = (
        leaderboard[
            [
                "pass_macro_f1",
                "pass_balanced_accuracy",
                "pass_directional_recall",
            ]
        ].all(axis=1)
    )

    return leaderboard.sort_values(
        [
            "eligible_for_adoption",
            "mean_weighted_macro_f1",
            "mean_directional_recall",
            "mean_balanced_accuracy",
        ],
        ascending=[
            False,
            False,
            False,
            False,
        ],
        kind="mergesort",
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# FINAL MODEL TRAINING
# ---------------------------------------------------------------------------
def train_final_xgb(
    data: pd.DataFrame,
    candidate_name: str,
    model_dir: Path,
) -> Tuple[Path, dict]:
    config = next(
        c
        for c in XGB_CANDIDATES
        if c["name"] == candidate_name
    )

    features = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
    )

    pipe = build_xgboost()

    if config["class_exponent"] is None:
        train_weight = (
            data["sample_weight"]
            .astype(float)
            .to_numpy()
        )
    else:
        train_weight = (
            custom_class_adjusted_weights(
                data["target"],
                data["sample_weight"],
                float(
                    config["class_exponent"]
                ),
            )
        )

    y_train_xgb = encode_xgb_target(
        data["target"]
    )

    pipe.fit(
        data[features],
        y_train_xgb,
        model__sample_weight=train_weight,
    )

    package = {
        "family": "XGBoost",
        "candidate": candidate_name,
        "pipeline": pipe,
        "labels": LABELS,
        "xgb_label_to_int": XGB_LABEL_TO_INT,
        "xgb_int_to_label": XGB_INT_TO_LABEL,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "class_exponent": (
            config["class_exponent"]
        ),
        "decision_rule": "ARGMAX",
        "development_year": 2025,
        "future_test_year": 2026,
        "model_status": (
            "FINAL_06D_LOCKED_"
            "AWAITING_2026_OUT_OF_TIME_TEST"
        ),
    }

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        model_dir
        / "stage06_2025_final_06d_xgboost_locked_v1_1.joblib"
    )

    joblib.dump(
        package,
        path,
    )

    return path, package


def train_final_ensemble(
    data: pd.DataFrame,
    candidate_name: str,
    model_dir: Path,
) -> Tuple[Path, dict]:
    config = next(
        c
        for c in ENSEMBLE_CANDIDATES
        if c["name"] == candidate_name
    )

    features = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
    )

    train_weight = (
        custom_class_adjusted_weights(
            data["target"],
            data["sample_weight"],
            exponent=1.0,
        )
    )

    et = build_extra_trees()
    lr = build_logistic()

    et.fit(
        data[features],
        data["target"],
        model__sample_weight=train_weight,
    )

    lr.fit(
        data[features],
        data["target"],
        model__sample_weight=train_weight,
    )

    alpha = float(
        config["et_alpha"]
    )

    package = {
        "family": "ET_LR_Ensemble",
        "candidate": candidate_name,
        "extra_trees_pipeline": et,
        "logistic_pipeline": lr,
        "et_alpha": alpha,
        "lr_alpha": 1.0 - alpha,
        "labels": LABELS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "class_exponent": 1.0,
        "decision_rule": (
            "ARGMAX("
            "alpha*ET_probability + "
            "(1-alpha)*LR_probability"
            ")"
        ),
        "development_year": 2025,
        "future_test_year": 2026,
        "model_status": (
            "FINAL_06D_LOCKED_"
            "AWAITING_2026_OUT_OF_TIME_TEST"
        ),
    }

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        model_dir
        / "stage06_2025_final_06d_et_lr_ensemble_locked_v1_1.joblib"
    )

    joblib.dump(
        package,
        path,
    )

    return path, package


# ---------------------------------------------------------------------------
# CHAPTER 6 TESTING REGISTER
# ---------------------------------------------------------------------------
def upsert_testing(
    root: Path,
    audit: dict,
    audit_path: Path,
    leaderboard_path: Path,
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

    selected = audit[
        "selected_metrics"
    ]

    new = pd.DataFrame([
        {
            "test_key": (
                "06D_2025_FINAL_BOUNDED_MODEL_EXPERIMENT"
            ),
            "stage": "06",
            "component": (
                "Short-Term Direction Prediction"
            ),
            "test_name": (
                "Final bounded 2025 alternative-model experiment"
            ),
            "test_type": (
                "Model comparison validation"
            ),
            "period": "2025 development year",
            "metric": (
                "GT-weighted Macro-F1 / Balanced Accuracy / "
                "Directional Mean Recall / per-class Precision-Recall-F1"
            ),
            "result": (
                f"decision={audit['adoption_decision']}; "
                f"selected={audit['selected_candidate']}; "
                f"weighted_f1={selected['mean_weighted_macro_f1']:.4f}; "
                f"balanced_acc={selected['mean_balanced_accuracy']:.4f}; "
                f"directional_recall={selected['mean_directional_recall']:.4f}"
            ),
            "status": audit["status"],
            "evidence_file": str(
                leaderboard_path
            ),
        },
        {
            "test_key": (
                "06D_FINAL_PRE2026_LOCK"
            ),
            "stage": "06",
            "component": (
                "Short-Term Direction Prediction"
            ),
            "test_name": (
                "Final pre-2026 temporal lock audit"
            ),
            "test_type": (
                "Temporal leakage / experiment-stop validation"
            ),
            "period": (
                "Before one-shot 2026 out-of-time test"
            ),
            "metric": (
                "2025-only / same rolling folds / "
                "group-disjoint / bounded search / final lock"
            ),
            "result": json.dumps(
                audit["safety_checks"],
                ensure_ascii=False,
            ),
            "status": audit["status"],
            "evidence_file": str(
                audit_path
            ),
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


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def run(project_root=".") -> None:
    root = root_path(project_root)

    baseline, stage06c = (
        ensure_prerequisites(root)
    )

    data = load_modeling_data(root)

    stage_ws = stage06_ws(root)
    eval_dir = stage_ws / "evaluation"
    model_dir = stage_ws / "model"
    audit_dir = root / "data" / "audit"

    for directory in [
        eval_dir,
        model_dir,
        audit_dir,
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    base_metrics = baseline.get(
        "selected_metrics",
        {},
    )

    baseline_f1 = float(
        base_metrics.get(
            "mean_weighted_macro_f1",
            0.393062,
        )
    )

    baseline_bal = float(
        base_metrics.get(
            "mean_balanced_accuracy",
            0.435108,
        )
    )

    baseline_up = float(
        base_metrics.get(
            "mean_UP_recall",
            0.248668,
        )
    )

    baseline_down = float(
        base_metrics.get(
            "mean_DOWN_recall",
            0.350696,
        )
    )

    baseline_neutral = float(
        base_metrics.get(
            "mean_NEUTRAL_recall",
            0.705960,
        )
    )

    baseline_directional = (
        baseline_up + baseline_down
    ) / 2.0

    print("=" * 100)
    print(
        "STAGE 06D — FINAL 2025-ONLY BOUNDED MODEL EXPERIMENT v1.1"
    )
    print("=" * 100)
    print(
        "Development year         : 2025 ONLY"
    )
    print(
        "2026 data                : NOT READ"
    )
    print(
        "Rows                     :",
        f"{len(data):,}",
    )
    print(
        "Effective GT weight      :",
        f"{data['sample_weight'].sum():.3f}",
    )
    print(
        "XGBoost version          :",
        xgb.__version__,
    )
    print("-" * 100)
    print(
        "Stage06A baseline        :",
        baseline.get(
            "selected_candidate",
            "EXTRATREES_EXP1",
        ),
    )
    print(
        "Baseline weighted F1     :",
        f"{baseline_f1:.4f}",
    )
    print(
        "Baseline balanced acc    :",
        f"{baseline_bal:.4f}",
    )
    print(
        "Baseline recalls         :",
        f"UP={baseline_up:.4f} | "
        f"DOWN={baseline_down:.4f} | "
        f"NEUTRAL={baseline_neutral:.4f}",
    )
    print(
        "Baseline directional mean:",
        f"{baseline_directional:.4f}",
    )
    print("-" * 100)
    print("FINAL ADOPTION RULE")
    print(
        f"  Weighted Macro-F1 >= {MIN_WEIGHTED_MACRO_F1:.3f}"
    )
    print(
        f"  Balanced Accuracy >= {MIN_BALANCED_ACCURACY:.3f}"
    )
    print(
        f"  Directional Mean Recall >= {MIN_DIRECTIONAL_MEAN_RECALL:.3f}"
    )
    print("-" * 100)
    print(
        "XGBoost candidates       :",
        [c["name"] for c in XGB_CANDIDATES],
    )
    print(
        "Ensemble candidates      :",
        [c["name"] for c in ENSEMBLE_CANDIDATES],
    )
    print(
        "Search space             : 5 candidates total"
    )
    print(
        "After Stage06D           : STOP ALL 2025 TUNING"
    )
    print("=" * 100)

    # ------------------------------------------------------------------
    # Evaluate bounded candidates.
    # ------------------------------------------------------------------
    xgb_metrics, xgb_oof = (
        evaluate_xgboost(data)
    )

    ensemble_metrics, ensemble_oof = (
        evaluate_ensemble(data)
    )

    fold_metrics = pd.concat(
        [
            xgb_metrics,
            ensemble_metrics,
        ],
        ignore_index=True,
        sort=False,
    )

    oof = pd.concat(
        [
            xgb_oof,
            ensemble_oof,
        ],
        ignore_index=True,
        sort=False,
    )

    leaderboard = (
        aggregate_candidate_metrics(
            fold_metrics
        )
    )

    eligible = leaderboard[
        leaderboard["eligible_for_adoption"]
    ].copy()

    # For transparent comparison, append the existing baseline as a reference
    # row. It is NOT a newly tuned candidate.
    baseline_reference = pd.DataFrame([
        {
            "candidate": "STAGE06A_V1_1_BASELINE",
            "family": "ExtraTrees",
            "mean_weighted_macro_f1": baseline_f1,
            "std_weighted_macro_f1": np.nan,
            "min_weighted_macro_f1": np.nan,
            "mean_raw_macro_f1": np.nan,
            "mean_balanced_accuracy": baseline_bal,
            "mean_UP_precision": np.nan,
            "mean_UP_recall": baseline_up,
            "mean_UP_f1": np.nan,
            "mean_DOWN_precision": np.nan,
            "mean_DOWN_recall": baseline_down,
            "mean_DOWN_f1": np.nan,
            "mean_NEUTRAL_precision": np.nan,
            "mean_NEUTRAL_recall": baseline_neutral,
            "mean_NEUTRAL_f1": np.nan,
            "mean_directional_recall": baseline_directional,
            "pass_macro_f1": (
                baseline_f1
                >= MIN_WEIGHTED_MACRO_F1
            ),
            "pass_balanced_accuracy": (
                baseline_bal
                >= MIN_BALANCED_ACCURACY
            ),
            "pass_directional_recall": (
                baseline_directional
                >= MIN_DIRECTIONAL_MEAN_RECALL
            ),
            "eligible_for_adoption": False,
        }
    ])

    leaderboard_with_baseline = (
        pd.concat(
            [
                leaderboard,
                baseline_reference,
            ],
            ignore_index=True,
            sort=False,
        )
    )

    # ------------------------------------------------------------------
    # Final decision.
    # ------------------------------------------------------------------
    if not eligible.empty:
        selected = (
            eligible
            .sort_values(
                [
                    "mean_weighted_macro_f1",
                    "mean_directional_recall",
                    "mean_balanced_accuracy",
                ],
                ascending=False,
                kind="mergesort",
            )
            .iloc[0]
        )

        candidate_name = str(
            selected["candidate"]
        )
        family = str(
            selected["family"]
        )

        if family == "XGBoost":
            final_model_path, model_package = (
                train_final_xgb(
                    data,
                    candidate_name,
                    model_dir,
                )
            )

        elif family == "ET_LR_Ensemble":
            final_model_path, model_package = (
                train_final_ensemble(
                    data,
                    candidate_name,
                    model_dir,
                )
            )

        else:
            raise RuntimeError(
                f"Unexpected selected family: {family}"
            )

        adoption_decision = (
            "ADOPT_STAGE06D_FINAL_MODEL"
        )

        final_model_status = (
            "FINAL_06D_LOCKED_"
            "AWAITING_2026_OUT_OF_TIME_TEST"
        )

        selected_metrics = {
            "mean_weighted_macro_f1": float(
                selected[
                    "mean_weighted_macro_f1"
                ]
            ),
            "mean_balanced_accuracy": float(
                selected[
                    "mean_balanced_accuracy"
                ]
            ),
            "mean_UP_precision": float(
                selected[
                    "mean_UP_precision"
                ]
            ),
            "mean_UP_recall": float(
                selected[
                    "mean_UP_recall"
                ]
            ),
            "mean_UP_f1": float(
                selected[
                    "mean_UP_f1"
                ]
            ),
            "mean_DOWN_precision": float(
                selected[
                    "mean_DOWN_precision"
                ]
            ),
            "mean_DOWN_recall": float(
                selected[
                    "mean_DOWN_recall"
                ]
            ),
            "mean_DOWN_f1": float(
                selected[
                    "mean_DOWN_f1"
                ]
            ),
            "mean_NEUTRAL_precision": float(
                selected[
                    "mean_NEUTRAL_precision"
                ]
            ),
            "mean_NEUTRAL_recall": float(
                selected[
                    "mean_NEUTRAL_recall"
                ]
            ),
            "mean_NEUTRAL_f1": float(
                selected[
                    "mean_NEUTRAL_f1"
                ]
            ),
            "mean_directional_recall": float(
                selected[
                    "mean_directional_recall"
                ]
            ),
        }

    else:
        # FINAL bounded experiment found no acceptable replacement.
        # Keep Stage06A v1.1 exactly as previously locked.
        candidate_name = (
            baseline.get(
                "selected_candidate",
                "EXTRATREES_EXP1",
            )
        )
        family = (
            baseline.get(
                "selected_family",
                "ExtraTreesClassifier",
            )
        )

        final_model_path = Path(
            baseline.get(
                "model_path",
                "",
            )
        )

        if not final_model_path.exists():
            raise RuntimeError(
                "No Stage06D candidate passed and the "
                "Stage06A v1.1 baseline model file is missing."
            )

        model_package = None

        adoption_decision = (
            "KEEP_STAGE06A_V1_1_BASELINE"
        )

        final_model_status = (
            "FINAL_BASELINE_LOCKED_"
            "AWAITING_2026_OUT_OF_TIME_TEST"
        )

        selected_metrics = {
            "mean_weighted_macro_f1": (
                baseline_f1
            ),
            "mean_balanced_accuracy": (
                baseline_bal
            ),
            "mean_UP_precision": np.nan,
            "mean_UP_recall": baseline_up,
            "mean_UP_f1": np.nan,
            "mean_DOWN_precision": np.nan,
            "mean_DOWN_recall": (
                baseline_down
            ),
            "mean_DOWN_f1": np.nan,
            "mean_NEUTRAL_precision": np.nan,
            "mean_NEUTRAL_recall": (
                baseline_neutral
            ),
            "mean_NEUTRAL_f1": np.nan,
            "mean_directional_recall": (
                baseline_directional
            ),
        }

    # ------------------------------------------------------------------
    # Save evidence.
    # ------------------------------------------------------------------
    fold_metrics_path = (
        eval_dir
        / "stage06_2025_final_06d_fold_metrics_v1_1.csv"
    )
    leaderboard_path = (
        eval_dir
        / "stage06_2025_final_06d_leaderboard_v1_1.csv"
    )
    oof_path = (
        eval_dir
        / "stage06_2025_final_06d_oof_predictions_v1_1.csv"
    )

    fold_metrics.to_csv(
        fold_metrics_path,
        index=False,
        encoding="utf-8-sig",
    )

    leaderboard_with_baseline.to_csv(
        leaderboard_path,
        index=False,
        encoding="utf-8-sig",
    )

    oof.to_csv(
        oof_path,
        index=False,
        encoding="utf-8-sig",
    )

    safety_checks = {
        "development_year_only_2025": bool(
            data["event_date"]
            .dt.year
            .eq(2025)
            .all()
        ),
        "2026_data_read_by_script": False,
        "same_rolling_folds_as_stage06abc": True,
        "chronological_validation": True,
        "group_disjoint_validation": True,
        "stage05_ground_truth_weight_used_for_training": True,
        "stage05_ground_truth_weight_used_for_validation_metrics": True,
        "extra_class_balance_applied_only_during_training": True,
        "forbidden_outcome_features_used": False,
        "bounded_candidate_count": 5,
        "additional_models_after_stage06d_permitted": False,
        "final_model_locked_before_2026": True,
        "xgboost_multiclass_target_encoding": "UP=0, DOWN=1, NEUTRAL=2",
    }

    audit = {
        "status": "PASS",

        "protocol": (
            "FINAL_2025_BOUNDED_EXPERIMENT_"
            "BEFORE_ONE_SHOT_2026_TEST"
        ),

        "development_year": 2025,
        "future_test_year": 2026,

        "rows": int(len(data)),
        "effective_gt_weight": float(
            data["sample_weight"].sum()
        ),

        "baseline": {
            "candidate": baseline.get(
                "selected_candidate",
                "EXTRATREES_EXP1",
            ),
            "weighted_macro_f1": baseline_f1,
            "balanced_accuracy": baseline_bal,
            "UP_recall": baseline_up,
            "DOWN_recall": baseline_down,
            "NEUTRAL_recall": baseline_neutral,
            "directional_mean_recall": (
                baseline_directional
            ),
        },

        "adoption_rule": {
            "min_weighted_macro_f1": (
                MIN_WEIGHTED_MACRO_F1
            ),
            "min_balanced_accuracy": (
                MIN_BALANCED_ACCURACY
            ),
            "min_directional_mean_recall": (
                MIN_DIRECTIONAL_MEAN_RECALL
            ),
        },

        "candidate_space": {
            "xgboost": XGB_CANDIDATES,
            "ensemble": ENSEMBLE_CANDIDATES,
            "total_candidates": 5,
            "search_is_final_and_bounded": True,
        },

        "eligible_06d_candidate_count": int(
            len(eligible)
        ),

        "adoption_decision": (
            adoption_decision
        ),

        "selected_candidate": (
            candidate_name
        ),

        "selected_family": family,

        "selected_metrics": (
            selected_metrics
        ),

        "final_model_status": (
            final_model_status
        ),

        "final_model_path": str(
            final_model_path
        ),

        "final_model_sha256": sha256(
            final_model_path
        ),

        "fold_metrics_path": str(
            fold_metrics_path
        ),

        "leaderboard_path": str(
            leaderboard_path
        ),

        "oof_predictions_path": str(
            oof_path
        ),

        "safety_checks": safety_checks,

        "experiment_stop_rule": (
            "Stage06D is the final 2025 development experiment. "
            "No Stage06E or additional 2025 model tuning is permitted. "
            "The next model evaluation must be the one-shot 2026 "
            "out-of-time test."
        ),

        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
    }

    audit_path = (
        audit_dir
        / "stage06_2025_final_06d_audit_v1_1.json"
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

    # Final immutable pre-2026 lock manifest.
    lock_manifest = {
        "lock_version": (
            "STAGE06_FINAL_PRE2026_LOCK_AFTER_06D_V1_1"
        ),

        "model_status": final_model_status,

        "adoption_decision": (
            adoption_decision
        ),

        "selected_candidate": (
            candidate_name
        ),

        "selected_family": family,

        "selected_metrics": (
            selected_metrics
        ),

        "model_path": str(
            final_model_path
        ),

        "model_sha256": sha256(
            final_model_path
        ),

        "development_year": 2025,

        "future_test_year": 2026,

        "2026_test_data_seen": False,

        "all_2025_tuning_stopped": True,

        "post_lock_rule": (
            "Do not modify model family, model parameters, feature set, "
            "training weights, probability fusion, adoption criteria, "
            "or thresholds after this lock. "
            "Run the 2026 out-of-time evaluation once."
        ),

        "locked_at": datetime.now().isoformat(
            timespec="seconds"
        ),
    }

    lock_path = (
        model_dir
        / "stage06_FINAL_pre2026_lock_after_06d_v1_1.json"
    )

    lock_path.write_text(
        json.dumps(
            lock_manifest,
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

    # ------------------------------------------------------------------
    # Console output.
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print(
        "STAGE 06D FINAL BOUNDED EXPERIMENT RESULT"
    )
    print("=" * 100)

    print(
        "Status                    :",
        audit["status"],
    )

    print(
        "Eligible 06D candidates   :",
        len(eligible),
    )

    print(
        "ADOPTION DECISION         :",
        adoption_decision,
    )

    print(
        "Selected candidate        :",
        candidate_name,
    )

    print(
        "Selected family           :",
        family,
    )

    print(
        "Selected weighted F1      :",
        f"{selected_metrics['mean_weighted_macro_f1']:.4f}",
    )

    print(
        "Selected balanced acc     :",
        f"{selected_metrics['mean_balanced_accuracy']:.4f}",
    )

    print(
        "Selected UP recall        :",
        f"{selected_metrics['mean_UP_recall']:.4f}",
    )

    print(
        "Selected DOWN recall      :",
        f"{selected_metrics['mean_DOWN_recall']:.4f}",
    )

    print(
        "Selected NEUTRAL recall   :",
        f"{selected_metrics['mean_NEUTRAL_recall']:.4f}",
    )

    print(
        "Selected directional mean :",
        f"{selected_metrics['mean_directional_recall']:.4f}",
    )

    print(
        "FINAL MODEL STATUS        :",
        final_model_status,
    )

    print(
        "FINAL MODEL               :",
        final_model_path,
    )

    print(
        "FINAL LOCK                :",
        lock_path,
    )

    print("-" * 100)
    print("06D leaderboard:")

    show_cols = [
        "candidate",
        "family",
        "mean_weighted_macro_f1",
        "mean_balanced_accuracy",
        "mean_UP_precision",
        "mean_UP_recall",
        "mean_DOWN_precision",
        "mean_DOWN_recall",
        "mean_NEUTRAL_recall",
        "mean_directional_recall",
        "eligible_for_adoption",
    ]

    print(
        leaderboard[
            show_cols
        ].to_string(index=False)
    )

    print("-" * 100)

    print(
        "2026 data read            : NO"
    )

    print(
        "ALL 2025 TUNING           : STOPPED"
    )

    print(
        "NEXT STEP                 : ONE-SHOT 2026 OUT-OF-TIME TEST"
    )

    print(
        "Audit                     :",
        audit_path,
    )

    print("=" * 100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project-root",
        default=".",
    )

    args = parser.parse_args()

    run(args.project_root)
