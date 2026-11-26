
"""
Stage 06C — 2025-Only Direction-Balanced Model Selection v1
============================================================

Purpose
-------
Resolve the Stage06B finding that optimizing only GT-weighted Macro-F1 can
produce an overly NEUTRAL model.

This script uses ONLY 2025 development data. It does NOT read 2026 test data.

Selection philosophy
--------------------
Primary metric remains GT-weighted Macro-F1, but a candidate is eligible for
final adoption only if it also satisfies predeclared directional constraints:

    mean GT-weighted Macro-F1 >= 0.400
    mean Balanced Accuracy    >= 0.430
    mean UP Recall            >= 0.250
    mean DOWN Recall          >= 0.350

Among candidates satisfying ALL constraints, choose the highest mean
GT-weighted Macro-F1, then Balanced Accuracy, then mean UP/DOWN recall.

If no candidate satisfies all constraints, retain the Stage06A v1.1 baseline.
This prevents selecting a model merely because it predicts NEUTRAL better.

Enhancements tested
-------------------
1. Leakage-safe directional derived features.
2. ExtraTrees training-side imbalance strategies:
   - GT weight only
   - custom class exponents
   - class_weight="balanced"
   - class_weight="balanced_subsample"
3. Modest probability calibration for class decision balance.

Important weighting rule
------------------------
Stage05 ground_truth_weight is ALWAYS retained because it corrects shared
same-stock/same-day events.

For custom exponent candidates, class balancing is applied through the custom
sample-weight adjustment.

For sklearn balanced / balanced_subsample candidates, NO custom class exponent
is additionally applied. The model receives the original Stage05
ground_truth_weight only, avoiding double class-balancing.

2026 must remain unopened until this script completes and the lock manifest is
accepted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


YEAR = 2025
FUTURE_TEST_YEAR = 2026
RANDOM_STATE = 606
LABELS = ["UP", "DOWN", "NEUTRAL"]

# ---------------------------------------------------------------------------
# PREDECLARED DIRECTION-BALANCED ADOPTION CONSTRAINTS
# ---------------------------------------------------------------------------
MIN_WEIGHTED_MACRO_F1 = 0.400
MIN_BALANCED_ACCURACY = 0.430
MIN_UP_RECALL = 0.250
MIN_DOWN_RECALL = 0.350

# Extra guard: the adopted candidate must still improve over the Stage06A
# baseline by at least 0.005 weighted Macro-F1.
MIN_BASELINE_F1_GAIN = 0.005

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

# Training-side imbalance strategies.
# mode:
#   gt_only     -> original Stage05 GT weights only
#   custom      -> custom class exponent × GT weights
#   sklearn     -> sklearn class_weight × original GT weights
TRAINING_STRATEGIES = [
    {
        "name": "GT_ONLY",
        "mode": "gt_only",
        "class_exponent": None,
        "class_weight": None,
    },
    {
        "name": "CUSTOM_EXP075",
        "mode": "custom",
        "class_exponent": 0.75,
        "class_weight": None,
    },
    {
        "name": "CUSTOM_EXP100",
        "mode": "custom",
        "class_exponent": 1.00,
        "class_weight": None,
    },
    {
        "name": "CUSTOM_EXP125",
        "mode": "custom",
        "class_exponent": 1.25,
        "class_weight": None,
    },
    {
        "name": "CUSTOM_EXP150",
        "mode": "custom",
        "class_exponent": 1.50,
        "class_weight": None,
    },
    {
        "name": "BALANCED",
        "mode": "sklearn",
        "class_exponent": None,
        "class_weight": "balanced",
    },
    {
        "name": "BALANCED_SUBSAMPLE",
        "mode": "sklearn",
        "class_exponent": None,
        "class_weight": "balanced_subsample",
    },
]

# Small predeclared decision-calibration set.
# tuple = name, UP multiplier, DOWN multiplier, NEUTRAL multiplier
CALIBRATIONS = [
    ("ARGMAX",         1.00, 1.00, 1.00),
    ("DIR_105",        1.05, 1.05, 1.00),
    ("DIR_110",        1.10, 1.10, 1.00),
    ("DIR_115",        1.15, 1.15, 1.00),
    ("DIR_120",        1.20, 1.20, 1.00),
    ("DIR_125",        1.25, 1.25, 1.00),
    ("UP110_DOWN120",  1.10, 1.20, 1.00),
    ("UP120_DOWN110",  1.20, 1.10, 1.00),
    ("NEUTRAL_095",    1.00, 1.00, 0.95),
    ("NEUTRAL_090",    1.00, 1.00, 0.90),
]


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


def stage06b_audit_path(root: Path) -> Path:
    return (
        root
        / "data"
        / "audit"
        / "stage06_2025_model_enhancement_audit_v1.json"
    )


def testing_register_path(root: Path) -> Path:
    return root / "data" / "audit" / "testing_register.csv"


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


def ensure_prerequisites(root: Path) -> Tuple[dict, dict]:
    baseline = load_json(baseline_audit_path(root))

    if str(baseline.get("status", "")).upper() != "PASS":
        raise RuntimeError("Stage06A v1.1 audit is not PASS.")

    safety = baseline.get("safety_checks", {})
    if safety.get("2026_data_read_by_script") is not False:
        raise RuntimeError(
            "Stage06A audit does not confirm that 2026 remained unread."
        )

    b_path = stage06b_audit_path(root)
    stage06b = load_json(b_path) if b_path.exists() else {}

    if stage06b:
        b_safety = stage06b.get("safety_checks", {})
        if b_safety.get("2026_data_read_by_script") is not False:
            raise RuntimeError(
                "Stage06B audit does not confirm that 2026 remained unread."
            )

    return baseline, stage06b


def safe_col(df: pd.DataFrame, col: str, default="") -> pd.Series:
    if col in df.columns:
        return df[col]
    return pd.Series(default, index=df.index)


def numeric(series: pd.Series, default=None) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce")
    if default is not None:
        out = out.fillna(default)
    return out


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
        neu
        - pd.concat([pos, neg], axis=1).max(axis=1)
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

    d["sentiment_x_confidence"] = sentiment * confidence
    d["absolute_sentiment_x_confidence"] = (
        sentiment.abs() * confidence
    )

    d["rule_direction_margin"] = rule_pos - rule_neg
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
            "Modeling dataset missing required columns: "
            + ", ".join(missing)
        )

    d["event_date"] = pd.to_datetime(
        d["event_date"],
        errors="coerce",
    )

    if d["event_date"].isna().any():
        raise RuntimeError("Invalid event_date in modeling data.")

    if not d["event_date"].dt.year.eq(YEAR).all():
        raise RuntimeError(
            "Temporal safety stop: non-2025 rows exist."
        )

    d["target"] = (
        d["target"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    if (~d["target"].isin(LABELS)).any():
        raise RuntimeError("Invalid target labels exist.")

    d["sample_weight"] = pd.to_numeric(
        d["sample_weight"],
        errors="coerce",
    ).fillna(0.0)

    if (d["sample_weight"] <= 0).any():
        raise RuntimeError(
            "Non-positive ground-truth weights exist."
        )

    d = add_derived_features(d)

    for c in NUMERIC_FEATURES:
        if c not in d.columns:
            d[c] = np.nan

    for c in CATEGORICAL_FEATURES:
        if c not in d.columns:
            d[c] = "UNKNOWN"

    chosen = set(
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    )
    leaked = sorted(
        c
        for c in chosen
        if c in FORBIDDEN_EXACT
        or any(
            c.startswith(prefix)
            for prefix in FORBIDDEN_PREFIXES
        )
    )

    if leaked:
        raise RuntimeError(
            f"Forbidden outcome/leakage features selected: {leaked}"
        )

    return d.reset_index(drop=True)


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


def build_model(class_weight=None) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight=class_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def build_pipeline(class_weight=None) -> Pipeline:
    return Pipeline([
        ("prep", make_preprocessor()),
        ("model", build_model(class_weight)),
    ])


def custom_class_weights(
    y: pd.Series,
    gt_weight: pd.Series,
    exponent: float,
) -> np.ndarray:
    y = y.astype(str).reset_index(drop=True)
    w = pd.to_numeric(
        gt_weight,
        errors="coerce",
    ).fillna(0.0).astype(float).reset_index(drop=True)

    totals = {
        label: float(w[y.eq(label)].sum())
        for label in LABELS
    }
    total = float(w.sum())

    factors: Dict[str, float] = {}

    for label in LABELS:
        denominator = totals.get(label, 0.0)
        if denominator <= 0:
            factors[label] = 1.0
        else:
            balanced = (
                total
                / (len(LABELS) * denominator)
            )
            factors[label] = (
                balanced ** float(exponent)
            )

    return np.array(
        [
            float(w.iloc[i])
            * factors[str(y.iloc[i])]
            for i in range(len(y))
        ],
        dtype=float,
    )


def fit_weights(
    strategy: dict,
    y: pd.Series,
    gt_weight: pd.Series,
) -> np.ndarray:
    """
    Exactly one class-balancing mechanism at a time.

    GT_ONLY / sklearn:
        sample_weight = Stage05 GT weight

    custom:
        sample_weight = GT weight * custom class factor
    """
    gt = pd.to_numeric(
        gt_weight,
        errors="coerce",
    ).fillna(0.0).astype(float).to_numpy()

    if strategy["mode"] == "custom":
        return custom_class_weights(
            y,
            gt_weight,
            float(strategy["class_exponent"]),
        )

    return gt


def split_fold(
    data: pd.DataFrame,
    spec: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    train_end = pd.Timestamp(spec["train_end"])
    val_start = pd.Timestamp(spec["val_start"])
    val_end = pd.Timestamp(spec["val_end"])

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
            f"{spec['fold']} remains group-overlapped."
        )

    if train.empty or val.empty:
        raise RuntimeError(
            f"{spec['fold']} has empty train/validation."
        )

    if train["event_date"].max() >= val["event_date"].min():
        raise RuntimeError(
            f"{spec['fold']} chronological order violated."
        )

    return train, val, overlap_rows


def apply_calibration(
    probabilities: np.ndarray,
    classes: np.ndarray,
    up_multiplier: float,
    down_multiplier: float,
    neutral_multiplier: float,
) -> np.ndarray:
    classes = np.asarray(classes).astype(str)

    adjusted = (
        probabilities.copy().astype(float)
    )

    multipliers = {
        "UP": float(up_multiplier),
        "DOWN": float(down_multiplier),
        "NEUTRAL": float(neutral_multiplier),
    }

    for j, cls in enumerate(classes):
        adjusted[:, j] *= multipliers.get(
            cls,
            1.0,
        )

    winner = np.argmax(adjusted, axis=1)
    return classes[winner]


def metric_bundle(
    y_true: pd.Series,
    y_pred: np.ndarray,
    weights: np.ndarray,
) -> dict:
    yt = y_true.astype(str).to_numpy()
    yp = np.asarray(y_pred).astype(str)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            yt,
            yp,
            labels=LABELS,
            sample_weight=weights,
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
        "weighted_accuracy": float(
            accuracy_score(
                yt,
                yp,
                sample_weight=weights,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                yt,
                yp,
                sample_weight=weights,
            )
        ),
        "UP_precision": float(precision[0]),
        "UP_recall": float(recall[0]),
        "UP_f1": float(f1[0]),
        "DOWN_precision": float(precision[1]),
        "DOWN_recall": float(recall[1]),
        "DOWN_f1": float(f1[1]),
        "NEUTRAL_precision": float(precision[2]),
        "NEUTRAL_recall": float(recall[2]),
        "NEUTRAL_f1": float(f1[2]),
        "directional_mean_recall": float(
            (recall[0] + recall[1]) / 2.0
        ),
        "confusion_matrix_raw": confusion_matrix(
            yt,
            yp,
            labels=LABELS,
        ).tolist(),
    }


def evaluate(
    data: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    features = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
    )

    metric_rows: List[dict] = []
    oof_rows: List[pd.DataFrame] = []

    for strategy in TRAINING_STRATEGIES:
        print(
            "\nTraining strategy:",
            strategy["name"],
        )

        for spec in ROLLING_FOLDS:
            train, val, overlap_removed = split_fold(
                data,
                spec,
            )

            pipeline = build_pipeline(
                strategy["class_weight"]
            )

            sample_weight = fit_weights(
                strategy,
                train["target"],
                train["sample_weight"],
            )

            pipeline.fit(
                train[features],
                train["target"],
                model__sample_weight=sample_weight,
            )

            probabilities = pipeline.predict_proba(
                val[features]
            )
            classes = (
                pipeline
                .named_steps["model"]
                .classes_
            )

            validation_weight = (
                val["sample_weight"]
                .astype(float)
                .to_numpy()
            )

            for (
                calibration,
                up_mult,
                down_mult,
                neutral_mult,
            ) in CALIBRATIONS:

                pred = apply_calibration(
                    probabilities,
                    classes,
                    up_mult,
                    down_mult,
                    neutral_mult,
                )

                metrics = metric_bundle(
                    val["target"],
                    pred,
                    validation_weight,
                )

                config = (
                    f"ET_{strategy['name']}_"
                    f"{calibration}"
                )

                metric_rows.append({
                    "config": config,
                    "training_strategy": (
                        strategy["name"]
                    ),
                    "weight_mode": strategy["mode"],
                    "class_exponent": (
                        strategy["class_exponent"]
                    ),
                    "class_weight": (
                        strategy["class_weight"]
                    ),
                    "calibration": calibration,
                    "up_multiplier": up_mult,
                    "down_multiplier": down_mult,
                    "neutral_multiplier": neutral_mult,
                    "fold": spec["fold"],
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

                tmp["config"] = config
                tmp["fold"] = spec["fold"]
                tmp["prediction"] = pred

                class_to_idx = {
                    str(c): i
                    for i, c in enumerate(classes)
                }
                for label in LABELS:
                    idx = class_to_idx.get(label)
                    tmp[f"prob_{label}"] = (
                        probabilities[:, idx]
                        if idx is not None
                        else np.nan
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


def aggregate(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    keys = [
        "config",
        "training_strategy",
        "weight_mode",
        "class_exponent",
        "class_weight",
        "calibration",
        "up_multiplier",
        "down_multiplier",
        "neutral_multiplier",
    ]

    # dropna=False keeps candidates whose optional class_exponent/class_weight
    # fields are empty.
    leaderboard = (
        metrics.groupby(
            keys,
            as_index=False,
            dropna=False,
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
    leaderboard["pass_up_recall"] = (
        leaderboard["mean_UP_recall"]
        >= MIN_UP_RECALL
    )
    leaderboard["pass_down_recall"] = (
        leaderboard["mean_DOWN_recall"]
        >= MIN_DOWN_RECALL
    )

    leaderboard["constraint_pass_count"] = (
        leaderboard[
            [
                "pass_macro_f1",
                "pass_balanced_accuracy",
                "pass_up_recall",
                "pass_down_recall",
            ]
        ]
        .astype(int)
        .sum(axis=1)
    )

    leaderboard["all_directional_constraints_pass"] = (
        leaderboard[
            [
                "pass_macro_f1",
                "pass_balanced_accuracy",
                "pass_up_recall",
                "pass_down_recall",
            ]
        ].all(axis=1)
    )

    # Useful reporting indicator only; it does NOT decide adoption.
    leaderboard["constraint_shortfall"] = (
        np.maximum(
            MIN_WEIGHTED_MACRO_F1
            - leaderboard["mean_weighted_macro_f1"],
            0,
        )
        + np.maximum(
            MIN_BALANCED_ACCURACY
            - leaderboard["mean_balanced_accuracy"],
            0,
        )
        + np.maximum(
            MIN_UP_RECALL
            - leaderboard["mean_UP_recall"],
            0,
        )
        + np.maximum(
            MIN_DOWN_RECALL
            - leaderboard["mean_DOWN_recall"],
            0,
        )
    )

    return leaderboard


def strategy_from_row(row: pd.Series) -> dict:
    name = str(row["training_strategy"])
    for strategy in TRAINING_STRATEGIES:
        if strategy["name"] == name:
            return strategy
    raise KeyError(name)


def train_locked_package(
    data: pd.DataFrame,
    selected: pd.Series,
    model_dir: Path,
) -> Tuple[Path, dict]:
    strategy = strategy_from_row(selected)

    pipeline = build_pipeline(
        strategy["class_weight"]
    )

    sample_weight = fit_weights(
        strategy,
        data["target"],
        data["sample_weight"],
    )

    features = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
    )

    pipeline.fit(
        data[features],
        data["target"],
        model__sample_weight=sample_weight,
    )

    calibration = {
        "name": str(selected["calibration"]),
        "UP": float(selected["up_multiplier"]),
        "DOWN": float(
            selected["down_multiplier"]
        ),
        "NEUTRAL": float(
            selected["neutral_multiplier"]
        ),
        "decision_rule": (
            "argmax("
            "predict_proba * class_multiplier"
            ")"
        ),
    }

    package = {
        "pipeline": pipeline,
        "labels": LABELS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": (
            CATEGORICAL_FEATURES
        ),
        "feature_set": (
            "CORE_TEMPORAL_2025_DIRECTION_BALANCED_V1"
        ),
        "training_strategy": strategy,
        "calibration": calibration,
        "selection_constraints": {
            "min_weighted_macro_f1": (
                MIN_WEIGHTED_MACRO_F1
            ),
            "min_balanced_accuracy": (
                MIN_BALANCED_ACCURACY
            ),
            "min_UP_recall": MIN_UP_RECALL,
            "min_DOWN_recall": MIN_DOWN_RECALL,
        },
        "development_year": YEAR,
        "future_test_year": FUTURE_TEST_YEAR,
        "model_status": (
            "DIRECTION_BALANCED_LOCKED_"
            "AWAITING_2026_OUT_OF_TIME_TEST"
        ),
    }

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        model_dir
        / "stage06_2025_direction_balanced_locked_model_v1.joblib"
    )

    joblib.dump(
        package,
        model_path,
    )

    return model_path, calibration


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

    new = pd.DataFrame([
        {
            "test_key": (
                "06C_2025_DIRECTION_BALANCED_SELECTION"
            ),
            "stage": "06",
            "component": (
                "Short-Term Direction Prediction"
            ),
            "test_name": (
                "2025-only direction-balanced model selection"
            ),
            "test_type": (
                "Multi-metric model validation"
            ),
            "period": "2025 development year",
            "metric": (
                "GT-weighted Macro-F1 + Balanced Accuracy "
                "+ UP Recall + DOWN Recall"
            ),
            "result": (
                f"decision={audit['adoption_decision']}; "
                f"selected={audit['selected_config']}; "
                f"weighted_f1={audit['selected_metrics']['mean_weighted_macro_f1']:.4f}; "
                f"balanced_acc={audit['selected_metrics']['mean_balanced_accuracy']:.4f}; "
                f"UP_recall={audit['selected_metrics']['mean_UP_recall']:.4f}; "
                f"DOWN_recall={audit['selected_metrics']['mean_DOWN_recall']:.4f}"
            ),
            "status": audit["status"],
            "evidence_file": str(
                leaderboard_path
            ),
        },
        {
            "test_key": (
                "06C_2025_PRE2026_DIRECTION_LOCK"
            ),
            "stage": "06",
            "component": (
                "Short-Term Direction Prediction"
            ),
            "test_name": (
                "Pre-2026 direction-balanced lock audit"
            ),
            "test_type": (
                "Temporal leakage validation"
            ),
            "period": (
                "Before 2026 out-of-time test"
            ),
            "metric": (
                "2025-only / group-disjoint / "
                "chronological / leakage-safe / "
                "model locked"
            ),
            "result": json.dumps(
                audit["safety_checks"],
                ensure_ascii=False,
            ),
            "status": audit["status"],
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


def baseline_metric(
    baseline: dict,
    key: str,
    fallback: float,
) -> float:
    selected = baseline.get(
        "selected_metrics",
        {},
    )
    return float(
        selected.get(
            key,
            fallback,
        )
    )


def run(project_root=".") -> None:
    root = root_path(project_root)

    baseline, stage06b = (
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

    baseline_f1 = baseline_metric(
        baseline,
        "mean_weighted_macro_f1",
        0.393062,
    )
    baseline_bal = baseline_metric(
        baseline,
        "mean_balanced_accuracy",
        0.435108,
    )
    baseline_up = baseline_metric(
        baseline,
        "mean_UP_recall",
        0.248668,
    )
    baseline_down = baseline_metric(
        baseline,
        "mean_DOWN_recall",
        0.350696,
    )
    baseline_neutral = baseline_metric(
        baseline,
        "mean_NEUTRAL_recall",
        0.705960,
    )
    baseline_directional = (
        baseline_up + baseline_down
    ) / 2.0

    print("=" * 96)
    print(
        "STAGE 06C — 2025-ONLY "
        "DIRECTION-BALANCED MODEL SELECTION"
    )
    print("=" * 96)
    print(
        "Development year        : 2025 ONLY"
    )
    print(
        "2026 data               : NOT READ"
    )
    print(
        "Rows                    :",
        f"{len(data):,}",
    )
    print(
        "Effective GT weight     :",
        f"{data['sample_weight'].sum():.3f}",
    )
    print("-" * 96)
    print(
        "Stage06A baseline F1     :",
        f"{baseline_f1:.4f}",
    )
    print(
        "Baseline balanced acc   :",
        f"{baseline_bal:.4f}",
    )
    print(
        "Baseline recalls        :",
        f"UP={baseline_up:.4f} | "
        f"DOWN={baseline_down:.4f} | "
        f"NEUTRAL={baseline_neutral:.4f}",
    )
    print(
        "Baseline directional R  :",
        f"{baseline_directional:.4f}",
    )

    if stage06b:
        print(
            "Stage06B finding        :",
            f"best F1={float(stage06b.get('best_enhanced_weighted_macro_f1', 0)):.4f}, "
            "but rejected here unless directional constraints pass",
        )

    print("-" * 96)
    print("STRICT ADOPTION CONSTRAINTS")
    print(
        f"  Weighted Macro-F1 >= {MIN_WEIGHTED_MACRO_F1:.3f}"
    )
    print(
        f"  Balanced Accuracy >= {MIN_BALANCED_ACCURACY:.3f}"
    )
    print(
        f"  UP Recall >= {MIN_UP_RECALL:.3f}"
    )
    print(
        f"  DOWN Recall >= {MIN_DOWN_RECALL:.3f}"
    )
    print(
        f"  Baseline F1 gain >= +{MIN_BASELINE_F1_GAIN:.3f}"
    )
    print("-" * 96)
    print(
        "Training strategies     :",
        len(TRAINING_STRATEGIES),
    )
    print(
        "Decision calibrations   :",
        len(CALIBRATIONS),
    )
    print(
        "Total configurations    :",
        len(TRAINING_STRATEGIES)
        * len(CALIBRATIONS),
    )
    print(
        "Model fits              :",
        len(TRAINING_STRATEGIES)
        * len(ROLLING_FOLDS),
        "(calibrations reuse probabilities)",
    )
    print("=" * 96)

    fold_metrics, oof = evaluate(data)
    leaderboard = aggregate(fold_metrics)

    # Baseline-relative gain.
    leaderboard["baseline_f1_gain"] = (
        leaderboard["mean_weighted_macro_f1"]
        - baseline_f1
    )
    leaderboard["pass_baseline_gain"] = (
        leaderboard["baseline_f1_gain"]
        >= MIN_BASELINE_F1_GAIN
    )

    leaderboard["eligible_for_adoption"] = (
        leaderboard[
            "all_directional_constraints_pass"
        ]
        & leaderboard["pass_baseline_gain"]
    )

    eligible = leaderboard[
        leaderboard["eligible_for_adoption"]
    ].copy()

    # Unconstrained winner for audit/reporting only.
    unconstrained = (
        leaderboard.sort_values(
            [
                "mean_weighted_macro_f1",
                "mean_balanced_accuracy",
                "mean_directional_recall",
            ],
            ascending=False,
            kind="mergesort",
        )
        .iloc[0]
    )

    # Best near-miss for diagnostic reporting only.
    near_miss = (
        leaderboard.sort_values(
            [
                "constraint_pass_count",
                "constraint_shortfall",
                "mean_weighted_macro_f1",
                "mean_balanced_accuracy",
                "mean_directional_recall",
            ],
            ascending=[
                False,
                True,
                False,
                False,
                False,
            ],
            kind="mergesort",
        )
        .iloc[0]
    )

    if not eligible.empty:
        selected = (
            eligible.sort_values(
                [
                    "mean_weighted_macro_f1",
                    "mean_balanced_accuracy",
                    "mean_directional_recall",
                ],
                ascending=False,
                kind="mergesort",
            )
            .iloc[0]
        )

        adoption_decision = (
            "ADOPT_DIRECTION_BALANCED_MODEL"
        )

        final_model_path, calibration = (
            train_locked_package(
                data,
                selected,
                model_dir,
            )
        )

        final_status = (
            "DIRECTION_BALANCED_LOCKED_"
            "AWAITING_2026_OUT_OF_TIME_TEST"
        )

    else:
        # No candidate met all predeclared criteria.
        # Retain Stage06A v1.1 baseline instead of overfitting 2025.
        selected = pd.Series({
            "config": baseline.get(
                "selected_candidate",
                "EXTRATREES_EXP1",
            ),
            "training_strategy": (
                "STAGE06A_V1_1_BASELINE"
            ),
            "weight_mode": "custom",
            "class_exponent": (
                baseline.get(
                    "selected_class_exponent",
                    1.0,
                )
            ),
            "class_weight": None,
            "calibration": "ARGMAX",
            "up_multiplier": 1.0,
            "down_multiplier": 1.0,
            "neutral_multiplier": 1.0,
            "mean_weighted_macro_f1": (
                baseline_f1
            ),
            "mean_balanced_accuracy": (
                baseline_bal
            ),
            "mean_UP_recall": baseline_up,
            "mean_DOWN_recall": baseline_down,
            "mean_NEUTRAL_recall": (
                baseline_neutral
            ),
            "mean_directional_recall": (
                baseline_directional
            ),
            "baseline_f1_gain": 0.0,
        })

        adoption_decision = (
            "KEEP_STAGE06A_V1_1_BASELINE"
        )

        final_model_path = Path(
            baseline.get("model_path", "")
        )

        if not final_model_path.exists():
            raise RuntimeError(
                "No candidate passed constraints and "
                "Stage06A baseline model file is missing."
            )

        calibration = {
            "name": "ARGMAX",
            "UP": 1.0,
            "DOWN": 1.0,
            "NEUTRAL": 1.0,
            "decision_rule": "ARGMAX",
        }

        final_status = (
            "BASELINE_DIRECTION_BALANCED_LOCK_"
            "AWAITING_2026_OUT_OF_TIME_TEST"
        )

    fold_metrics_path = (
        eval_dir
        / "stage06_2025_direction_balanced_fold_metrics_v1.csv"
    )
    leaderboard_path = (
        eval_dir
        / "stage06_2025_direction_balanced_leaderboard_v1.csv"
    )
    oof_path = (
        eval_dir
        / "stage06_2025_direction_balanced_oof_v1.csv"
    )

    fold_metrics.to_csv(
        fold_metrics_path,
        index=False,
        encoding="utf-8-sig",
    )

    leaderboard.sort_values(
        [
            "eligible_for_adoption",
            "constraint_pass_count",
            "mean_weighted_macro_f1",
            "mean_balanced_accuracy",
            "mean_directional_recall",
        ],
        ascending=[
            False,
            False,
            False,
            False,
            False,
        ],
        kind="mergesort",
    ).to_csv(
        leaderboard_path,
        index=False,
        encoding="utf-8-sig",
    )

    oof.to_csv(
        oof_path,
        index=False,
        encoding="utf-8-sig",
    )

    selected_metrics = {
        "mean_weighted_macro_f1": float(
            selected["mean_weighted_macro_f1"]
        ),
        "mean_balanced_accuracy": float(
            selected["mean_balanced_accuracy"]
        ),
        "mean_UP_recall": float(
            selected["mean_UP_recall"]
        ),
        "mean_DOWN_recall": float(
            selected["mean_DOWN_recall"]
        ),
        "mean_NEUTRAL_recall": float(
            selected["mean_NEUTRAL_recall"]
        ),
        "mean_directional_recall": float(
            selected["mean_directional_recall"]
        ),
    }

    safety_checks = {
        "development_year_only_2025": bool(
            data["event_date"]
            .dt.year
            .eq(2025)
            .all()
        ),
        "2026_data_read_by_script": False,
        "chronological_rolling_folds": True,
        "group_disjoint_rolling_folds": True,
        "ground_truth_weight_always_used": True,
        "class_balancing_not_double_applied": True,
        "forbidden_outcome_features_used": False,
        "selection_constraints_predeclared_before_2026": True,
        "final_model_locked_before_2026": True,
    }

    audit = {
        "status": "PASS",
        "protocol": (
            "2025_ONLY_DIRECTION_BALANCED_SELECTION_"
            "BEFORE_2026_TEST"
        ),
        "rows": int(len(data)),
        "effective_gt_weight": float(
            data["sample_weight"].sum()
        ),

        "baseline": {
            "model": baseline.get(
                "selected_candidate",
                "EXTRATREES_EXP1",
            ),
            "mean_weighted_macro_f1": (
                baseline_f1
            ),
            "mean_balanced_accuracy": (
                baseline_bal
            ),
            "mean_UP_recall": baseline_up,
            "mean_DOWN_recall": (
                baseline_down
            ),
            "mean_NEUTRAL_recall": (
                baseline_neutral
            ),
            "mean_directional_recall": (
                baseline_directional
            ),
        },

        "stage06b_experimental_finding": {
            "best_weighted_macro_f1": (
                stage06b.get(
                    "best_enhanced_weighted_macro_f1"
                )
                if stage06b
                else None
            ),
            "best_UP_recall": (
                stage06b.get(
                    "best_enhanced_UP_recall"
                )
                if stage06b
                else None
            ),
            "best_DOWN_recall": (
                stage06b.get(
                    "best_enhanced_DOWN_recall"
                )
                if stage06b
                else None
            ),
            "note": (
                "Stage06B is retained as evidence that "
                "single-metric optimization can over-favor NEUTRAL."
            ),
        },

        "adoption_constraints": {
            "min_weighted_macro_f1": (
                MIN_WEIGHTED_MACRO_F1
            ),
            "min_balanced_accuracy": (
                MIN_BALANCED_ACCURACY
            ),
            "min_UP_recall": (
                MIN_UP_RECALL
            ),
            "min_DOWN_recall": (
                MIN_DOWN_RECALL
            ),
            "min_baseline_f1_gain": (
                MIN_BASELINE_F1_GAIN
            ),
        },

        "eligible_candidate_count": int(
            len(eligible)
        ),

        "unconstrained_best_config": str(
            unconstrained["config"]
        ),
        "unconstrained_best_metrics": {
            "weighted_macro_f1": float(
                unconstrained[
                    "mean_weighted_macro_f1"
                ]
            ),
            "balanced_accuracy": float(
                unconstrained[
                    "mean_balanced_accuracy"
                ]
            ),
            "UP_recall": float(
                unconstrained[
                    "mean_UP_recall"
                ]
            ),
            "DOWN_recall": float(
                unconstrained[
                    "mean_DOWN_recall"
                ]
            ),
            "NEUTRAL_recall": float(
                unconstrained[
                    "mean_NEUTRAL_recall"
                ]
            ),
            "directional_mean_recall": float(
                unconstrained[
                    "mean_directional_recall"
                ]
            ),
            "all_constraints_pass": bool(
                unconstrained[
                    "all_directional_constraints_pass"
                ]
            ),
        },

        "best_near_miss_config": str(
            near_miss["config"]
        ),
        "best_near_miss_constraint_pass_count": int(
            near_miss[
                "constraint_pass_count"
            ]
        ),

        "adoption_decision": (
            adoption_decision
        ),
        "selected_config": str(
            selected["config"]
        ),
        "selected_training_strategy": str(
            selected["training_strategy"]
        ),
        "selected_calibration": (
            calibration
        ),
        "selected_metrics": selected_metrics,
        "final_model_status": final_status,
        "final_model_path": str(
            final_model_path
        ),
        "final_model_sha256": sha256(
            final_model_path
        ),

        "training_strategies_tested": (
            TRAINING_STRATEGIES
        ),
        "calibrations_tested": [
            {
                "name": name,
                "UP": up,
                "DOWN": down,
                "NEUTRAL": neutral,
            }
            for (
                name,
                up,
                down,
                neutral,
            ) in CALIBRATIONS
        ],

        "safety_checks": safety_checks,
        "leaderboard_path": str(
            leaderboard_path
        ),
        "fold_metrics_path": str(
            fold_metrics_path
        ),
        "oof_path": str(oof_path),
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
    }

    audit_path = (
        audit_dir
        / "stage06_2025_direction_balanced_audit_v1.json"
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

    lock_manifest = {
        "lock_version": (
            "STAGE06_PRE2026_DIRECTION_BALANCED_V1"
        ),
        "model_status": final_status,
        "adoption_decision": (
            adoption_decision
        ),
        "selected_config": str(
            selected["config"]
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
        "selection_rule": (
            "Highest GT-weighted Macro-F1 among "
            "candidates satisfying all predeclared "
            "directional constraints; otherwise "
            "retain Stage06A v1.1 baseline."
        ),
        "constraints": audit[
            "adoption_constraints"
        ],
        "selected_metrics": (
            selected_metrics
        ),
        "locked_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "post_test_rule": (
            "After the first 2026 out-of-time test, "
            "do not change model, features, weighting, "
            "class calibration, or selection thresholds."
        ),
    }

    lock_manifest_path = (
        model_dir
        / "stage06_final_pre2026_direction_balanced_lock_v1.json"
    )
    lock_manifest_path.write_text(
        json.dumps(
            lock_manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    upsert_testing(
        root,
        audit,
        audit_path,
        leaderboard_path,
    )

    print("\n" + "=" * 96)
    print(
        "STAGE 06C 2025 DIRECTION-BALANCED RESULT"
    )
    print("=" * 96)
    print(
        "Status                    :",
        audit["status"],
    )
    print(
        "Eligible strict candidates:",
        len(eligible),
    )
    print(
        "Unconstrained best config :",
        unconstrained["config"],
    )
    print(
        "Unconstrained weighted F1 :",
        f"{float(unconstrained['mean_weighted_macro_f1']):.4f}",
    )
    print(
        "Unconstrained recalls     :",
        f"UP={float(unconstrained['mean_UP_recall']):.4f} | "
        f"DOWN={float(unconstrained['mean_DOWN_recall']):.4f} | "
        f"NEUTRAL={float(unconstrained['mean_NEUTRAL_recall']):.4f}",
    )
    print("-" * 96)
    print(
        "ADOPTION DECISION         :",
        adoption_decision,
    )
    print(
        "Selected config           :",
        selected["config"],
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
        final_status,
    )
    print(
        "FINAL MODEL               :",
        final_model_path,
    )
    print(
        "LOCK MANIFEST             :",
        lock_manifest_path,
    )

    print("-" * 96)
    print("Top STRICT-ELIGIBLE configurations:")
    show_cols = [
        "config",
        "mean_weighted_macro_f1",
        "mean_balanced_accuracy",
        "mean_UP_recall",
        "mean_DOWN_recall",
        "mean_NEUTRAL_recall",
        "mean_directional_recall",
        "baseline_f1_gain",
    ]

    if eligible.empty:
        print(
            "  NONE — Stage06A baseline retained."
        )
    else:
        print(
            eligible.sort_values(
                [
                    "mean_weighted_macro_f1",
                    "mean_balanced_accuracy",
                    "mean_directional_recall",
                ],
                ascending=False,
            )[show_cols]
            .head(12)
            .to_string(index=False)
        )

    print("-" * 96)
    print("Best near-miss / diagnostic candidates:")
    print(
        leaderboard.sort_values(
            [
                "constraint_pass_count",
                "constraint_shortfall",
                "mean_weighted_macro_f1",
            ],
            ascending=[
                False,
                True,
                False,
            ],
        )[
            [
                "config",
                "constraint_pass_count",
                "mean_weighted_macro_f1",
                "mean_balanced_accuracy",
                "mean_UP_recall",
                "mean_DOWN_recall",
                "mean_NEUTRAL_recall",
                "mean_directional_recall",
            ]
        ]
        .head(12)
        .to_string(index=False)
    )

    print("-" * 96)
    print(
        "2026 data read             : NO"
    )
    print(
        "Audit                      :",
        audit_path,
    )
    print(
        "NEXT STEP                  : "
        "one-shot 2026 out-of-time test "
        "after accepting this lock"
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
