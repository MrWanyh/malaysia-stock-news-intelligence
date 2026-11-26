
"""
Stage 06B — 2025-Only Direction Model Enhancement v1
======================================================
Purpose
-------
Improve the official Stage06 direction model using ONLY 2025 development data.

NO 2026 data are read by this script.

Enhancement areas
-----------------
A. Leakage-safe directional derived features
B. ExtraTrees class-balance strength
C. Probability decision calibration for UP / DOWN / NEUTRAL

Methodology
-----------
- Development year: 2025 only
- Target: Stage05 reaction_label (UP / DOWN / NEUTRAL)
- Sample weight: Stage05 ground_truth_weight
- Validation: same chronological + group-disjoint rolling folds as Stage06A
- Primary metric: mean GT-weighted Macro-F1
- Tie-breaks: balanced accuracy, minority mean recall
- Baseline: Stage06A v1.1 selected ExtraTrees model
- Enhanced model replaces baseline only if mean weighted Macro-F1 improves
  by at least MIN_ADOPTION_GAIN.

The selected 2025 model is retrained on all eligible 2025 rows and LOCKED
before any 2026 out-of-time test is opened.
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
TEST_YEAR = 2026
RANDOM_STATE = 606
LABELS = ["UP", "DOWN", "NEUTRAL"]

MIN_ADOPTION_GAIN = 0.005  # 0.5 percentage-point Macro-F1 gain required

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
    # FinBERT direction / certainty
    "finbert_direction_margin",
    "finbert_direction_strength",
    "finbert_top_probability",
    "finbert_entropy",
    "neutral_vs_direction_margin",

    # Hybrid sentiment interactions
    "sentiment_x_confidence",
    "absolute_sentiment_x_confidence",

    # Rule direction / strength
    "rule_direction_margin",
    "rule_direction_strength",
    "rule_score_x_confidence",

    # Match / evidence interactions
    "match_x_sentiment_confidence",
    "direction_strength_x_match",

    # Safe temporal publication descriptors
    "publication_hour_local",
    "publication_weekday",
    "publication_month",

    # Decision-source flags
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

# Predeclared class-balance search. 2026 is not used to choose among these.
CLASS_EXPONENTS = [0.75, 1.00, 1.25, 1.50]

# Predeclared post-probability decision calibrations.
# Tuple = (UP multiplier, DOWN multiplier, NEUTRAL multiplier)
CALIBRATIONS = [
    ("ARGMAX",            1.00, 1.00, 1.00),
    ("DIR_105",           1.05, 1.05, 1.00),
    ("DIR_110",           1.10, 1.10, 1.00),
    ("DIR_115",           1.15, 1.15, 1.00),
    ("DIR_120",           1.20, 1.20, 1.00),
    ("DIR_125",           1.25, 1.25, 1.00),
    ("UP110_DOWN120",     1.10, 1.20, 1.00),
    ("UP120_DOWN110",     1.20, 1.10, 1.00),
    ("UP115_DOWN125",     1.15, 1.25, 1.00),
    ("UP125_DOWN115",     1.25, 1.15, 1.00),
]


def root_path(value=".") -> Path:
    return Path(value).resolve()


def ws(root: Path) -> Path:
    return root / "historical_workspaces" / "stage06_2025"


def modeling_path(root: Path) -> Path:
    return ws(root) / "data" / "stage06_2025_modeling_dataset.csv"


def baseline_audit_path(root: Path) -> Path:
    return root / "data" / "audit" / "stage06_2025_model_development_audit_v1_1.json"


def baseline_fold_metrics_path(root: Path) -> Path:
    return ws(root) / "evaluation" / "stage06_2025_fold_metrics_v1_1.csv"


def testing_register_path(root: Path) -> Path:
    return root / "data" / "audit" / "testing_register.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_baseline_pass(root: Path) -> dict:
    p = baseline_audit_path(root)
    if not p.exists():
        raise RuntimeError(
            "Stage06A v1.1 audit is missing. "
            "Run stage06a_2025_only_model_development_v1_1.py first."
        )

    audit = json.loads(p.read_text(encoding="utf-8"))

    if str(audit.get("status", "")).upper() != "PASS":
        raise RuntimeError(
            f"Stage06A v1.1 audit status is {audit.get('status')}, not PASS."
        )

    if int(audit.get("development_rows", 0)) <= 0:
        raise RuntimeError("Stage06A v1.1 development rows are invalid.")

    safety = audit.get("safety_checks", {})
    if safety.get("2026_data_read_by_script") is not False:
        raise RuntimeError(
            "Baseline audit does not confirm 2026 data remained unread."
        )

    return audit


def numeric(series: pd.Series, default=np.nan) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce")
    if default is not np.nan:
        out = out.fillna(default)
    return out


def safe_col(df: pd.DataFrame, col: str, default="") -> pd.Series:
    if col in df.columns:
        return df[col]
    return pd.Series(default, index=df.index)


def add_derived_features(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()

    pos = numeric(safe_col(d, "positive_prob", np.nan))
    neg = numeric(safe_col(d, "negative_prob", np.nan))
    neu = numeric(safe_col(d, "neutral_prob", np.nan))

    score = numeric(safe_col(d, "sentiment_score_v2", np.nan))
    conf = numeric(safe_col(d, "sentiment_confidence_v2", np.nan))

    rule_pos = numeric(safe_col(d, "rule_positive_strength", 0), default=0)
    rule_neg = numeric(safe_col(d, "rule_negative_strength", 0), default=0)
    rule_score = numeric(safe_col(d, "rule_score", 0), default=0)
    match_score = numeric(safe_col(d, "match_score", np.nan))

    # Directional FinBERT information.
    d["finbert_direction_margin"] = pos - neg
    d["finbert_direction_strength"] = (pos - neg).abs()
    d["finbert_top_probability"] = pd.concat(
        [pos, neg, neu], axis=1
    ).max(axis=1)
    d["neutral_vs_direction_margin"] = neu - pd.concat(
        [pos, neg], axis=1
    ).max(axis=1)

    # Normalized entropy in [0,1] where 1 = uncertain / flat.
    probs = np.column_stack(
        [
            pos.fillna(0).to_numpy(float),
            neg.fillna(0).to_numpy(float),
            neu.fillna(0).to_numpy(float),
        ]
    )
    probs = np.clip(probs, 1e-12, 1.0)
    ent = -(probs * np.log(probs)).sum(axis=1) / math.log(3.0)
    d["finbert_entropy"] = ent

    # Hybrid interactions.
    d["sentiment_x_confidence"] = score * conf
    d["absolute_sentiment_x_confidence"] = score.abs() * conf

    # Rule interactions.
    d["rule_direction_margin"] = rule_pos - rule_neg
    d["rule_direction_strength"] = (rule_pos - rule_neg).abs()
    d["rule_score_x_confidence"] = rule_score * conf

    # Matching / sentiment interactions.
    d["match_x_sentiment_confidence"] = match_score * conf
    d["direction_strength_x_match"] = (
        d["finbert_direction_strength"] * match_score
    )

    # Publication-time features are known before the market outcome.
    pub = pd.to_datetime(
        safe_col(d, "published_datetime", ""),
        errors="coerce",
        utc=True,
    )
    try:
        local = pub.dt.tz_convert("Asia/Kuala_Lumpur")
    except Exception:
        local = pub

    d["publication_hour_local"] = local.dt.hour
    d["publication_weekday"] = local.dt.weekday
    d["publication_month"] = local.dt.month

    source = safe_col(d, "decision_source", "").astype(str).str.upper()
    d["strong_positive_override_flag"] = source.eq(
        "STRONG_POSITIVE_EVENT_OVERRIDE"
    ).astype(int)
    d["strong_negative_override_flag"] = source.eq(
        "STRONG_NEGATIVE_EVENT_OVERRIDE"
    ).astype(int)
    d["mixed_event_flag"] = source.eq("MIXED_EVENT_RULE").astype(int)
    d["unsupported_negative_neutral_flag"] = source.eq(
        "UNSUPPORTED_NEGATIVE_TO_NEUTRAL"
    ).astype(int)
    d["positive_recovery_flag"] = source.eq(
        "POSITIVE_EVENT_RECOVERY"
    ).astype(int)

    return d


def load_data(root: Path) -> pd.DataFrame:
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
            f"Stage06 modeling dataset missing required columns: {missing}"
        )

    d["event_date"] = pd.to_datetime(d["event_date"], errors="coerce")
    if d["event_date"].isna().any():
        raise RuntimeError("Invalid event_date exists in modeling dataset.")

    if not d["event_date"].dt.year.eq(YEAR).all():
        raise RuntimeError(
            "Temporal safety stop: modeling dataset contains non-2025 event dates."
        )

    d["target"] = d["target"].astype(str).str.upper().str.strip()
    if (~d["target"].isin(LABELS)).any():
        raise RuntimeError("Invalid target label exists.")

    d["sample_weight"] = pd.to_numeric(
        d["sample_weight"], errors="coerce"
    ).fillna(0.0)

    if (d["sample_weight"] <= 0).any():
        raise RuntimeError("Non-positive ground_truth/sample weight exists.")

    d = add_derived_features(d)

    # Defensive schema completion.
    for c in NUMERIC_FEATURES:
        if c not in d.columns:
            d[c] = np.nan
    for c in CATEGORICAL_FEATURES:
        if c not in d.columns:
            d[c] = "UNKNOWN"

    # Strict leakage audit.
    selected = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    leaked = sorted(
        c for c in selected
        if c in FORBIDDEN_EXACT
        or any(c.startswith(prefix) for prefix in FORBIDDEN_PREFIXES)
    )
    if leaked:
        raise RuntimeError(
            f"Forbidden/leaky features selected: {leaked}"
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
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_ohe()),
    ])

    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])


def build_model() -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=3,
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("prep", make_preprocessor()),
        ("model", build_model()),
    ])


def class_adjusted_weights(
    y: pd.Series,
    base_weight: pd.Series,
    exponent: float,
) -> np.ndarray:
    y = y.astype(str).reset_index(drop=True)
    w = pd.to_numeric(
        base_weight, errors="coerce"
    ).fillna(0.0).astype(float).reset_index(drop=True)

    class_totals = {
        lab: float(w[y.eq(lab)].sum())
        for lab in LABELS
    }

    total = float(w.sum())
    factors: Dict[str, float] = {}

    for lab in LABELS:
        denom = class_totals.get(lab, 0.0)
        if denom <= 0:
            factors[lab] = 1.0
        else:
            balanced = total / (len(LABELS) * denom)
            factors[lab] = balanced ** float(exponent)

    return np.array(
        [
            float(w.iloc[i]) * factors[str(y.iloc[i])]
            for i in range(len(y))
        ],
        dtype=float,
    )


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

    val_groups = set(val["group_id"].astype(str))
    overlap_rows = int(
        train["group_id"].astype(str).isin(val_groups).sum()
    )

    if overlap_rows:
        train = train[
            ~train["group_id"].astype(str).isin(val_groups)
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
            f"{spec['fold']} train/validation is empty."
        )

    if train["event_date"].max() >= val["event_date"].min():
        raise RuntimeError(
            f"{spec['fold']} chronological order violated."
        )

    return train, val, overlap_rows


def metric_bundle(
    y_true: pd.Series,
    y_pred: np.ndarray,
    weights: np.ndarray,
) -> dict:
    yt = y_true.astype(str).to_numpy()
    yp = np.asarray(y_pred).astype(str)

    p, r, f, _ = precision_recall_fscore_support(
        yt,
        yp,
        labels=LABELS,
        sample_weight=weights,
        zero_division=0,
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
        "UP_precision": float(p[0]),
        "UP_recall": float(r[0]),
        "UP_f1": float(f[0]),
        "DOWN_precision": float(p[1]),
        "DOWN_recall": float(r[1]),
        "DOWN_f1": float(f[1]),
        "NEUTRAL_precision": float(p[2]),
        "NEUTRAL_recall": float(r[2]),
        "NEUTRAL_f1": float(f[2]),
        "minority_mean_recall": float((r[0] + r[1]) / 2.0),
        "confusion_matrix_raw": confusion_matrix(
            yt,
            yp,
            labels=LABELS,
        ).tolist(),
    }


def apply_calibration(
    probabilities: np.ndarray,
    classes: np.ndarray,
    up_mult: float,
    down_mult: float,
    neutral_mult: float,
) -> np.ndarray:
    classes = np.asarray(classes).astype(str)
    adjusted = probabilities.copy().astype(float)

    multiplier_map = {
        "UP": float(up_mult),
        "DOWN": float(down_mult),
        "NEUTRAL": float(neutral_mult),
    }

    for j, cls in enumerate(classes):
        adjusted[:, j] *= multiplier_map.get(cls, 1.0)

    idx = np.argmax(adjusted, axis=1)
    return classes[idx]


def evaluate_enhancements(
    data: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    all_metric_rows: List[dict] = []
    all_oof_rows: List[pd.DataFrame] = []

    # Train once per exponent per fold, then reuse probabilities for all
    # calibration rules.
    for exponent in CLASS_EXPONENTS:
        print(f"\nClass exponent {exponent:.2f}")

        for spec in ROLLING_FOLDS:
            train, val, overlap_removed = split_fold(
                data,
                spec,
            )

            pipe = build_pipeline()

            train_weights = class_adjusted_weights(
                train["target"],
                train["sample_weight"],
                exponent,
            )

            pipe.fit(
                train[features],
                train["target"],
                model__sample_weight=train_weights,
            )

            probs = pipe.predict_proba(val[features])
            classes = pipe.named_steps["model"].classes_
            val_weights = val["sample_weight"].astype(float).to_numpy()

            for (
                calibration_name,
                up_mult,
                down_mult,
                neutral_mult,
            ) in CALIBRATIONS:
                pred = apply_calibration(
                    probs,
                    classes,
                    up_mult,
                    down_mult,
                    neutral_mult,
                )

                metrics = metric_bundle(
                    val["target"],
                    pred,
                    val_weights,
                )

                config_name = (
                    f"ET_EXP{exponent:g}_{calibration_name}"
                )

                all_metric_rows.append({
                    "config": config_name,
                    "class_exponent": exponent,
                    "calibration": calibration_name,
                    "up_multiplier": up_mult,
                    "down_multiplier": down_mult,
                    "neutral_multiplier": neutral_mult,
                    "fold": spec["fold"],
                    "train_rows": len(train),
                    "validation_rows": len(val),
                    "group_overlap_rows_removed": overlap_removed,
                    "train_end": spec["train_end"],
                    "validation_start": spec["val_start"],
                    "validation_end": spec["val_end"],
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

                tmp["config"] = config_name
                tmp["fold"] = spec["fold"]
                tmp["prediction"] = pred

                # Save raw model probabilities by semantic class name.
                class_to_idx = {
                    str(c): i
                    for i, c in enumerate(classes)
                }
                for lab in LABELS:
                    idx = class_to_idx.get(lab)
                    tmp[f"prob_{lab}"] = (
                        probs[:, idx]
                        if idx is not None
                        else np.nan
                    )

                all_oof_rows.append(tmp)

            print(
                f"  {spec['fold']} complete | "
                f"train={len(train):,}, val={len(val):,}"
            )

    return (
        pd.DataFrame(all_metric_rows),
        pd.concat(all_oof_rows, ignore_index=True),
    )


def make_leaderboard(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    grouped = (
        metrics.groupby(
            [
                "config",
                "class_exponent",
                "calibration",
                "up_multiplier",
                "down_multiplier",
                "neutral_multiplier",
            ],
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
            mean_minority_recall=(
                "minority_mean_recall",
                "mean",
            ),
        )
    )

    return grouped.sort_values(
        [
            "mean_weighted_macro_f1",
            "mean_balanced_accuracy",
            "mean_minority_recall",
        ],
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)


def train_final_package(
    data: pd.DataFrame,
    selected: pd.Series,
    out_dir: Path,
) -> Tuple[Path, dict]:
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    exponent = float(selected["class_exponent"])
    weights = class_adjusted_weights(
        data["target"],
        data["sample_weight"],
        exponent,
    )

    pipe = build_pipeline()
    pipe.fit(
        data[features],
        data["target"],
        model__sample_weight=weights,
    )

    calibration = {
        "name": str(selected["calibration"]),
        "UP": float(selected["up_multiplier"]),
        "DOWN": float(selected["down_multiplier"]),
        "NEUTRAL": float(selected["neutral_multiplier"]),
        "decision_rule": (
            "argmax("
            "predict_proba * class_probability_multiplier"
            ")"
        ),
    }

    package = {
        "pipeline": pipe,
        "labels": LABELS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_set": "CORE_TEMPORAL_2025_DIRECTIONAL_V1",
        "class_exponent": exponent,
        "calibration": calibration,
        "development_year": YEAR,
        "future_test_year": TEST_YEAR,
        "model_status": (
            "ENHANCED_LOCKED_AWAITING_2026_OUT_OF_TIME_TEST"
        ),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = (
        out_dir
        / "stage06_2025_enhanced_locked_model_v1.joblib"
    )
    joblib.dump(package, model_path)

    return model_path, calibration


def upsert_testing(
    root: Path,
    audit: dict,
    audit_path: Path,
    leaderboard_path: Path,
) -> None:
    p = testing_register_path(root)

    old = (
        pd.read_csv(p, dtype=str).fillna("")
        if p.exists()
        else pd.DataFrame()
    )

    new = pd.DataFrame([
        {
            "test_key": "06B_2025_MODEL_ENHANCEMENT",
            "stage": "06",
            "component": "Short-Term Direction Prediction",
            "test_name": (
                "2025-only directional feature, class-weight "
                "and decision-calibration enhancement"
            ),
            "test_type": "Model enhancement validation",
            "period": "2025 development year",
            "metric": (
                "GT-weighted Macro-F1 / balanced accuracy / "
                "UP-DOWN recall"
            ),
            "result": (
                f"baseline={audit['baseline_weighted_macro_f1']:.4f}; "
                f"best_enhanced={audit['best_enhanced_weighted_macro_f1']:.4f}; "
                f"gain={audit['macro_f1_gain']:+.4f}; "
                f"decision={audit['adoption_decision']}"
            ),
            "status": audit["status"],
            "evidence_file": str(leaderboard_path),
        },
        {
            "test_key": "06B_2025_PRE2026_LOCK_AUDIT",
            "stage": "06",
            "component": "Short-Term Direction Prediction",
            "test_name": "Enhanced model pre-2026 lock audit",
            "test_type": "Temporal leakage validation",
            "period": "Before 2026 out-of-time test",
            "metric": (
                "2025-only enhancement / forbidden-feature audit / "
                "model locked before test"
            ),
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
    baseline = ensure_baseline_pass(root)
    data = load_data(root)

    stage_ws = ws(root)
    eval_dir = stage_ws / "evaluation"
    model_dir = stage_ws / "model"
    audit_dir = root / "data" / "audit"

    eval_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    baseline_selected = baseline.get("selected_metrics", {})
    baseline_f1 = float(
        baseline_selected.get(
            "mean_weighted_macro_f1",
            0.393062,
        )
    )
    baseline_bal = float(
        baseline_selected.get(
            "mean_balanced_accuracy",
            0.435108,
        )
    )
    baseline_up = float(
        baseline_selected.get(
            "mean_UP_recall",
            0.248668,
        )
    )
    baseline_down = float(
        baseline_selected.get(
            "mean_DOWN_recall",
            0.350696,
        )
    )
    baseline_neutral = float(
        baseline_selected.get(
            "mean_NEUTRAL_recall",
            0.705960,
        )
    )

    print("=" * 92)
    print("STAGE 06B — 2025-ONLY MODEL ENHANCEMENT")
    print("=" * 92)
    print("Development year       : 2025 ONLY")
    print("2026 data              : NOT READ")
    print("Rows                   :", f"{len(data):,}")
    print(
        "Effective GT weight    :",
        f"{data['sample_weight'].sum():.3f}",
    )
    print(
        "Baseline model         :",
        baseline.get("selected_candidate", "EXTRATREES_EXP1"),
    )
    print(
        "Baseline weighted F1   :",
        f"{baseline_f1:.4f}",
    )
    print(
        "Baseline recalls       :",
        f"UP={baseline_up:.4f} | "
        f"DOWN={baseline_down:.4f} | "
        f"NEUTRAL={baseline_neutral:.4f}",
    )
    print(
        "Enhancement search     :",
        f"{len(CLASS_EXPONENTS)} class exponents × "
        f"{len(CALIBRATIONS)} calibrations",
    )
    print(
        "Primary metric         : GT-weighted Macro-F1"
    )
    print(
        "Adoption gate          :",
        f"minimum +{MIN_ADOPTION_GAIN:.3f} Macro-F1",
    )
    print("=" * 92)

    fold_metrics, oof = evaluate_enhancements(data)
    leaderboard = make_leaderboard(fold_metrics)

    best = leaderboard.iloc[0]
    best_f1 = float(best["mean_weighted_macro_f1"])
    gain = best_f1 - baseline_f1

    if gain >= MIN_ADOPTION_GAIN:
        adoption = "ADOPT_ENHANCED_MODEL"
        selected_model_path, calibration = train_final_package(
            data,
            best,
            model_dir,
        )
        final_status = (
            "ENHANCED_LOCKED_AWAITING_2026_OUT_OF_TIME_TEST"
        )
    else:
        adoption = "KEEP_STAGE06A_V1_1_BASELINE"
        selected_model_path = Path(
            baseline.get("model_path", "")
        )
        calibration = {
            "name": "BASELINE_ARGMAX",
            "UP": 1.0,
            "DOWN": 1.0,
            "NEUTRAL": 1.0,
        }
        final_status = (
            "BASELINE_LOCK_RETAINED_AWAITING_2026_OUT_OF_TIME_TEST"
        )

    fold_metrics_path = (
        eval_dir
        / "stage06_2025_enhancement_fold_metrics_v1.csv"
    )
    leaderboard_path = (
        eval_dir
        / "stage06_2025_enhancement_leaderboard_v1.csv"
    )
    oof_path = (
        eval_dir
        / "stage06_2025_enhancement_oof_predictions_v1.csv"
    )

    fold_metrics.to_csv(
        fold_metrics_path,
        index=False,
        encoding="utf-8-sig",
    )
    leaderboard.to_csv(
        leaderboard_path,
        index=False,
        encoding="utf-8-sig",
    )
    oof.to_csv(
        oof_path,
        index=False,
        encoding="utf-8-sig",
    )

    top = leaderboard.head(15).copy()

    safety_checks = {
        "development_year_only_2025": bool(
            data["event_date"].dt.year.eq(2025).all()
        ),
        "2026_data_read_by_script": False,
        "chronological_rolling_folds": True,
        "group_disjoint_rolling_folds": True,
        "ground_truth_weight_used": True,
        "forbidden_outcome_features_used": False,
        "all_enhancements_predeclared_before_2026_test": True,
        "model_locked_before_2026_test": True,
    }

    audit = {
        "status": "PASS"
        if all(
            [
                safety_checks["development_year_only_2025"],
                not safety_checks["2026_data_read_by_script"],
                safety_checks["chronological_rolling_folds"],
                safety_checks["group_disjoint_rolling_folds"],
                safety_checks["ground_truth_weight_used"],
                not safety_checks["forbidden_outcome_features_used"],
                safety_checks[
                    "all_enhancements_predeclared_before_2026_test"
                ],
                safety_checks["model_locked_before_2026_test"],
            ]
        )
        else "FAIL",
        "protocol": "2025_ONLY_ENHANCEMENT_BEFORE_2026_TEST",
        "rows": int(len(data)),
        "effective_gt_weight": float(
            data["sample_weight"].sum()
        ),
        "baseline_model": baseline.get(
            "selected_candidate",
            "EXTRATREES_EXP1",
        ),
        "baseline_weighted_macro_f1": baseline_f1,
        "baseline_balanced_accuracy": baseline_bal,
        "baseline_UP_recall": baseline_up,
        "baseline_DOWN_recall": baseline_down,
        "baseline_NEUTRAL_recall": baseline_neutral,
        "best_enhanced_config": str(best["config"]),
        "best_enhanced_class_exponent": float(
            best["class_exponent"]
        ),
        "best_enhanced_calibration": str(
            best["calibration"]
        ),
        "best_enhanced_probability_multipliers": {
            "UP": float(best["up_multiplier"]),
            "DOWN": float(best["down_multiplier"]),
            "NEUTRAL": float(best["neutral_multiplier"]),
        },
        "best_enhanced_weighted_macro_f1": best_f1,
        "best_enhanced_balanced_accuracy": float(
            best["mean_balanced_accuracy"]
        ),
        "best_enhanced_UP_recall": float(
            best["mean_UP_recall"]
        ),
        "best_enhanced_DOWN_recall": float(
            best["mean_DOWN_recall"]
        ),
        "best_enhanced_NEUTRAL_recall": float(
            best["mean_NEUTRAL_recall"]
        ),
        "best_enhanced_UP_precision": float(
            best["mean_UP_precision"]
        ),
        "best_enhanced_DOWN_precision": float(
            best["mean_DOWN_precision"]
        ),
        "macro_f1_gain": gain,
        "minimum_adoption_gain": MIN_ADOPTION_GAIN,
        "adoption_decision": adoption,
        "final_model_status": final_status,
        "final_model_path": str(selected_model_path),
        "final_calibration": calibration,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "class_exponents_tested": CLASS_EXPONENTS,
        "calibrations_tested": [
            {
                "name": name,
                "UP": up,
                "DOWN": down,
                "NEUTRAL": neutral,
            }
            for name, up, down, neutral in CALIBRATIONS
        ],
        "top_15_configs": top.to_dict("records"),
        "safety_checks": safety_checks,
        "leaderboard_path": str(leaderboard_path),
        "fold_metrics_path": str(fold_metrics_path),
        "oof_predictions_path": str(oof_path),
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
    }

    if selected_model_path.exists():
        audit["final_model_sha256"] = sha256(
            selected_model_path
        )

    audit_path = (
        audit_dir
        / "stage06_2025_model_enhancement_audit_v1.json"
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
        "model_status": final_status,
        "adoption_decision": adoption,
        "model_path": str(selected_model_path),
        "development_year": 2025,
        "future_test_year": 2026,
        "2026_test_data_seen": False,
        "primary_metric": "GT-weighted Macro-F1",
        "baseline_weighted_macro_f1": baseline_f1,
        "selected_weighted_macro_f1": (
            best_f1
            if adoption == "ADOPT_ENHANCED_MODEL"
            else baseline_f1
        ),
        "selected_config": (
            str(best["config"])
            if adoption == "ADOPT_ENHANCED_MODEL"
            else baseline.get(
                "selected_candidate",
                "EXTRATREES_EXP1",
            )
        ),
        "probability_calibration": calibration,
        "locked_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "rule": (
            "Do not change features, class weighting, calibration, "
            "or model settings after the first 2026 out-of-time test."
        ),
    }

    lock_manifest_path = (
        model_dir
        / "stage06_final_pre2026_lock_manifest.json"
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

    print("\n" + "=" * 92)
    print("STAGE 06B 2025 ENHANCEMENT RESULT")
    print("=" * 92)
    print("Status                  :", audit["status"])
    print(
        "Baseline weighted F1    :",
        f"{baseline_f1:.4f}",
    )
    print(
        "Best enhanced weighted F1:",
        f"{best_f1:.4f}",
    )
    print(
        "Macro-F1 gain           :",
        f"{gain:+.4f}",
    )
    print(
        "Best config             :",
        best["config"],
    )
    print(
        "Class exponent          :",
        f"{float(best['class_exponent']):.2f}",
    )
    print(
        "Calibration             :",
        best["calibration"],
    )
    print(
        "Probability multipliers :",
        f"UP={float(best['up_multiplier']):.2f} | "
        f"DOWN={float(best['down_multiplier']):.2f} | "
        f"NEUTRAL={float(best['neutral_multiplier']):.2f}",
    )
    print(
        "Balanced accuracy       :",
        f"{float(best['mean_balanced_accuracy']):.4f}",
    )
    print(
        "UP recall               :",
        f"{float(best['mean_UP_recall']):.4f}",
    )
    print(
        "DOWN recall             :",
        f"{float(best['mean_DOWN_recall']):.4f}",
    )
    print(
        "NEUTRAL recall          :",
        f"{float(best['mean_NEUTRAL_recall']):.4f}",
    )
    print("-" * 92)
    print("ADOPTION DECISION        :", adoption)
    print("FINAL MODEL STATUS       :", final_status)
    print("FINAL MODEL              :", selected_model_path)
    print("LOCK MANIFEST            :", lock_manifest_path)
    print("-" * 92)
    print("Top configurations:")
    show_cols = [
        "config",
        "mean_weighted_macro_f1",
        "mean_balanced_accuracy",
        "mean_UP_recall",
        "mean_DOWN_recall",
        "mean_NEUTRAL_recall",
    ]
    print(
        leaderboard[show_cols]
        .head(12)
        .to_string(index=False)
    )
    print("-" * 92)
    print("2026 data read           : NO")
    print(
        "NEXT STEP                : one-shot 2026 out-of-time test "
        "ONLY after this model is accepted as locked"
    )
    print("Audit                    :", audit_path)
    print("=" * 92)

    if audit["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    run(args.project_root)
