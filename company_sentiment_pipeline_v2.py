"""
04 Company-Specific Financial Sentiment Analysis v2
===================================================

This is a HYBRID target-specific sentiment layer built on frozen 03 v4.6.3.

Why v2 exists
-------------
04 v1 raw FinBERT achieved:
- Accuracy 65.3%
- Macro-F1 65.9%
- POSITIVE recall only 47.2%

The error pattern was mainly:
- strong positive company events -> NEUTRAL;
- some neutral items -> NEGATIVE.

v2 therefore keeps FinBERT probabilities but adds a GENERAL financial-event
polarity layer. It does NOT hard-code specific news titles or specific Bursa
companies.

The old 75 labeled pairs are a DEVELOPMENT set only for v2.
A new group-disjoint blind holdout must be used for final v2 evaluation.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import company_sentiment_pipeline_v1 as base

SCHEMA_VERSION = "2.0"
MODEL_NAME = base.MODEL_NAME
SEED = 20260808

STRONG_POSITIVE_PATTERNS = [
    # Contract / project / order wins.
    (r"\b(?:bag(?:s|ged)?|win(?:s|ning)?|won|secure(?:s|d)?|land(?:s|ed)?|"
     r"award(?:s|ed)?|obtain(?:s|ed)?|receive(?:s|d)?)\b.{0,55}"
     r"\b(?:contract|project|job|order|tender|deal|work package)\b", "contract_win", 1.00),

    # Explicit positive earnings / revenue.
    (r"\b(?:profit|earnings|revenue|sales|income)\b.{0,45}"
     r"\b(?:rise|rises|rose|up|higher|increase|increases|increased|jump|jumps|"
     r"surge|surges|grow|grows|growth|improve|improves|improved|rebound|recovery)\b",
     "financial_improvement", 0.95),

    (r"\b(?:record|strong|robust|better[- ]than[- ]expected|beat(?:s|ing)?)\b.{0,30}"
     r"\b(?:profit|earnings|revenue|sales|results?)\b",
     "strong_results", 0.95),

    (r"\b(?:upgrade|upgrades|upgraded)\b.{0,45}\b(?:stock|share|company|target|rating)\b|"
     r"\b(?:target price|TP)\b.{0,30}\b(?:raised|higher|increase|increased)\b",
     "analyst_upgrade", 0.85),

    (r"\b(?:declares?|announces?|raises?|increases?)\b.{0,35}\b(?:dividend|distribution)\b",
     "dividend_positive", 0.90),

    (r"\b(?:boost|boosts|boosted|lift|lifts|lifted|enhance|enhances|strengthen|strengthens)\b"
     r".{0,50}\b(?:earnings|profit|revenue|income|order book|prospects?|growth)\b",
     "benefit_signal", 0.85),
]

STRONG_NEGATIVE_PATTERNS = [
    (r"(?:"
     r"\b(?:profit|earnings|revenue|sales|income)\b.{0,45}"
     r"\b(?:fall|falls|fell|drop|drops|dropped|lower|decline|declines|declined|"
     r"slump|slumps|weaker|down)\b"
     r"|"
     r"\b(?:lower|weaker|falling|declining|reduced)\b.{0,35}"
     r"\b(?:profit|earnings|revenue|sales|income)\b"
     r")",
     "financial_deterioration", 0.95),

    (r"\b(?:net loss|loss widens|posts? (?:a )?loss|reports? (?:a )?loss)\b",
     "loss", 1.00),

    (r"\b(?:qualified opinion|adverse opinion|disclaimer of opinion)\b",
     "audit_warning", 1.00),

    (r"\b(?:downgrade|downgrades|downgraded)\b",
     "downgrade", 0.90),

    (r"\b(?:probe|investigation|investigated|lawsuit|litigation|fine|penalty|"
     r"default|breach|fraud|warning|suspension|suspended)\b",
     "legal_regulatory_risk", 0.90),

    (r"\b(?:dispute|claim|arbitration)\b.{0,60}\b(?:RM|US\$|\$|million|billion|loss|cost|risk)\b",
     "material_dispute", 0.80),
]

# Signals that an apparently positive transaction should remain neutral unless
# the target-specific text also states a direct benefit.
AMBIGUOUS_TRANSACTION_PATTERNS = [
    r"\b(?:acquire|acquires|acquiring|acquisition|buy|buys|buying|purchase|purchases)\b",
    r"\b(?:sell|sells|selling|dispose|disposes|disposal|divest|divests|divestment)\b",
    r"\b(?:stake|shareholding|joint venture|JV|MOU|memorandum of understanding)\b",
]

MIXED_CONNECTORS = re.compile(r"\b(?:but|however|despite|although|while|even as)\b", re.I)


def normalize_text(value: object) -> str:
    return base.normalize_space(value)


def natural_model_text(row: pd.Series, chunk: str) -> str:
    """
    FinBERT is a classifier, not an instruction-following LLM.
    Feed it natural financial text rather than prompt-like prefixes.
    """
    title = normalize_text(row.get("title", ""))
    chunk = normalize_text(chunk)

    # sentiment_context often already contains the title; avoid duplicating it.
    title_key = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
    chunk_key = re.sub(r"[^a-z0-9]+", " ", chunk.lower()).strip()

    if title_key and title_key in chunk_key:
        return chunk
    if title and chunk:
        return f"{title}. {chunk}"
    return chunk or title


def _pattern_score(text: str, patterns) -> Tuple[float, List[str]]:
    best = 0.0
    reasons: List[str] = []
    for pattern, reason, weight in patterns:
        if re.search(pattern, text, re.I | re.S):
            best = max(best, float(weight))
            reasons.append(reason)
    return best, list(dict.fromkeys(reasons))


def event_polarity(row: pd.Series, evidence_text: str) -> Dict[str, object]:
    """
    General event-level polarity detector.

    It intentionally does NOT say "acquisition = positive" because acquisitions,
    disposals and stake transactions can have different effects for buyer/target/
    seller. Those remain FinBERT-led unless a direct benefit/harm cue is present.
    """
    text = normalize_text(evidence_text)
    positive_strength, positive_reasons = _pattern_score(text, STRONG_POSITIVE_PATTERNS)
    negative_strength, negative_reasons = _pattern_score(text, STRONG_NEGATIVE_PATTERNS)

    transaction = any(re.search(p, text, re.I) for p in AMBIGUOUS_TRANSACTION_PATTERNS)

    # If the only positive cue is generic transaction language, do not override.
    # Direct contract wins / financial improvement remain eligible.
    if transaction and positive_strength > 0:
        direct_benefit = any(
            r in positive_reasons
            for r in {
                "contract_win", "financial_improvement", "strong_results",
                "analyst_upgrade", "dividend_positive", "benefit_signal"
            }
        )
        if not direct_benefit:
            positive_strength = min(positive_strength, 0.45)

    mixed = bool(
        positive_strength >= 0.75
        and negative_strength >= 0.75
    )
    if MIXED_CONNECTORS.search(text) and positive_strength >= 0.65 and negative_strength >= 0.65:
        mixed = True

    return {
        "rule_positive_strength": round(positive_strength, 4),
        "rule_negative_strength": round(negative_strength, 4),
        "rule_score": round(positive_strength - negative_strength, 4),
        "rule_positive_reasons": " | ".join(positive_reasons),
        "rule_negative_reasons": " | ".join(negative_reasons),
        "rule_mixed": int(mixed),
        "transaction_context": int(transaction),
    }


def hybrid_decision(
    finbert_probs: Dict[str, float],
    rule: Dict[str, object],
) -> Dict[str, object]:
    p = float(finbert_probs["positive"])
    n = float(finbert_probs["negative"])
    u = float(finbert_probs["neutral"])
    finbert_label = max(finbert_probs.items(), key=lambda kv: kv[1])[0].upper()
    finbert_score = p - n

    rp = float(rule["rule_positive_strength"])
    rn = float(rule["rule_negative_strength"])
    mixed = bool(rule["rule_mixed"])

    label = finbert_label
    source = "FINBERT"
    review = 0

    if mixed:
        label = "NEUTRAL"
        source = "MIXED_EVENT_RULE"
        review = 1
    elif rp >= 0.90 and rn < 0.65:
        # Strong explicit company benefit: contract win / strong result / dividend.
        label = "POSITIVE"
        source = "STRONG_POSITIVE_EVENT_OVERRIDE"
    elif rn >= 0.90 and rp < 0.65:
        label = "NEGATIVE"
        source = "STRONG_NEGATIVE_EVENT_OVERRIDE"
    elif rp >= 0.80 and finbert_label == "NEUTRAL" and n < 0.70:
        label = "POSITIVE"
        source = "POSITIVE_EVENT_RECOVERY"
    elif rn >= 0.80 and finbert_label == "NEUTRAL" and p < 0.70:
        label = "NEGATIVE"
        source = "NEGATIVE_EVENT_RECOVERY"
    elif finbert_label == "NEGATIVE" and rn < 0.55 and u >= 0.30:
        # v1 sometimes treated neutral corporate/transaction language as negative.
        label = "NEUTRAL"
        source = "UNSUPPORTED_NEGATIVE_TO_NEUTRAL"
        review = 1

    # Continuous feature for 05. The rule layer is intentionally secondary.
    rule_score = float(rule["rule_score"])
    hybrid_score = 0.70 * finbert_score + 0.30 * rule_score
    hybrid_score = max(-1.0, min(1.0, hybrid_score))

    if label == "POSITIVE":
        confidence = max(p, 0.70 if rp >= 0.80 else p)
    elif label == "NEGATIVE":
        confidence = max(n, 0.70 if rn >= 0.80 else n)
    else:
        confidence = u

    if max(p, n, u) < 0.55:
        review = 1

    return {
        "finbert_label": finbert_label,
        "finbert_score": round(finbert_score, 6),
        "sentiment_label_v2": label,
        "sentiment_score_v2": round(hybrid_score, 6),
        "sentiment_confidence_v2": round(float(confidence), 6),
        "decision_source": source,
        "manual_review_required_v2": int(review),
    }


def run_company_sentiment_v2(config: Optional[base.SentimentConfig] = None) -> dict:
    config = config or base.SentimentConfig()
    started = base.utc_now()
    run_id = "SENTV2_" + base.stable_hash(started, 12)

    input_df, input_path = base.load_04_input(config)
    evidence_df, row_to_evidence = base.build_evidence_table(input_df)

    # Replace prompt-like v1 model text with natural target-specific financial text.
    for idx, ev in evidence_df.iterrows():
        row_idx = int(ev["input_row_index"])
        evidence_df.at[idx, "model_text"] = natural_model_text(
            input_df.loc[row_idx],
            ev["evidence_text"],
        )

    print("=" * 80)
    print("04 Company-Specific Financial Sentiment v2")
    print("=" * 80)
    print("Upstream: 03 v4.6.5")
    print("Input:", input_path)
    print("Pairs:", len(input_df))
    print("Evidence chunks:", len(evidence_df))
    print("Model:", config.model_name)
    print("Hybrid layer: FinBERT + general financial-event polarity")
    print("=" * 80)

    scorer = base.FinBERTScorer(config)
    probs = scorer.score_texts(evidence_df["model_text"].astype(str).tolist())

    evidence_df["positive_prob"] = [x["positive"] for x in probs]
    evidence_df["negative_prob"] = [x["negative"] for x in probs]
    evidence_df["neutral_prob"] = [x["neutral"] for x in probs]

    chunk_rules = []
    for _, ev in evidence_df.iterrows():
        row = input_df.loc[int(ev["input_row_index"])]
        chunk_rules.append(event_polarity(row, ev["evidence_text"]))
    rule_df = pd.DataFrame(chunk_rules)
    evidence_df = pd.concat(
        [evidence_df.reset_index(drop=True), rule_df.reset_index(drop=True)],
        axis=1,
    )
    evidence_df["sentiment_run_id_v2"] = run_id

    output_rows = []
    for row_idx, row in input_df.iterrows():
        positions = row_to_evidence.get(row_idx, [])
        subset = evidence_df.iloc[positions]

        if subset.empty:
            fin = {"positive": 0.0, "negative": 0.0, "neutral": 1.0}
            rule = {
                "rule_positive_strength": 0.0,
                "rule_negative_strength": 0.0,
                "rule_score": 0.0,
                "rule_positive_reasons": "",
                "rule_negative_reasons": "",
                "rule_mixed": 0,
                "transaction_context": 0,
            }
        else:
            fin = {
                "positive": float(subset["positive_prob"].astype(float).mean()),
                "negative": float(subset["negative_prob"].astype(float).mean()),
                "neutral": float(subset["neutral_prob"].astype(float).mean()),
            }
            rp_idx = subset["rule_positive_strength"].astype(float).idxmax()
            rn_idx = subset["rule_negative_strength"].astype(float).idxmax()
            rule = {
                "rule_positive_strength": float(subset["rule_positive_strength"].astype(float).max()),
                "rule_negative_strength": float(subset["rule_negative_strength"].astype(float).max()),
                "rule_score": (
                    float(subset["rule_positive_strength"].astype(float).max())
                    - float(subset["rule_negative_strength"].astype(float).max())
                ),
                "rule_positive_reasons": " | ".join(
                    x for x in subset["rule_positive_reasons"].astype(str).unique()
                    if x.strip()
                ),
                "rule_negative_reasons": " | ".join(
                    x for x in subset["rule_negative_reasons"].astype(str).unique()
                    if x.strip()
                ),
                "rule_mixed": int(subset["rule_mixed"].astype(int).max()),
                "transaction_context": int(subset["transaction_context"].astype(int).max()),
            }

        decision = hybrid_decision(fin, rule)

        out = row.to_dict()
        out.update({
            "sentiment_run_id_v2": run_id,
            "model_name": config.model_name,
            "positive_prob": round(fin["positive"], 6),
            "negative_prob": round(fin["negative"], 6),
            "neutral_prob": round(fin["neutral"], 6),
            **rule,
            **decision,
            "sentiment_usable_05_v2": 1,
            "scored_at_v2": base.utc_now(),
        })
        output_rows.append(out)

    results = pd.DataFrame(output_rows)

    review = results[
        pd.to_numeric(
            results["manual_review_required_v2"], errors="coerce"
        ).fillna(0).astype(int).eq(1)
    ].copy()

    latest = config.latest_dir
    archive = config.archive_dir
    latest.mkdir(parents=True, exist_ok=True)
    archive.mkdir(parents=True, exist_ok=True)

    base.atomic_csv(results, config.root() / "company_sentiment_results_v2.csv")
    base.atomic_csv(results, latest / "company_sentiment_results_v2.csv")
    base.atomic_csv(evidence_df, config.root() / "sentiment_evidence_v2.csv")
    base.atomic_csv(evidence_df, latest / "sentiment_evidence_v2.csv")
    base.atomic_csv(review, config.root() / "sentiment_review_queue_v2.csv")
    base.atomic_csv(review, latest / "sentiment_review_queue_v2.csv")

    base.atomic_csv(
        results,
        archive / f"{run_id}_company_sentiment_results_v2.csv",
    )

    meta = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "started_at": started,
        "completed_at": base.utc_now(),
        "input_rows": int(len(input_df)),
        "output_rows": int(len(results)),
        "positive_rows": int(results["sentiment_label_v2"].eq("POSITIVE").sum()),
        "negative_rows": int(results["sentiment_label_v2"].eq("NEGATIVE").sum()),
        "neutral_rows": int(results["sentiment_label_v2"].eq("NEUTRAL").sum()),
        "review_rows": int(len(review)),
        "decision_sources": results["decision_source"].value_counts().to_dict(),
        "methodology_note": (
            "v2 uses general financial-event rules plus FinBERT. "
            "The old 75-pair labeled set is development data only."
        ),
    }
    (latest / "sentiment_v2_run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("v2 completed.")
    print(results["sentiment_label_v2"].value_counts())
    print()
    print("Decision sources:")
    print(results["decision_source"].value_counts())
    print()
    print("Manual review:", len(review))
    print("=" * 80)

    return {
        "meta": meta,
        "results": results,
        "evidence": evidence_df,
        "review": review,
    }


def score_development_set(
    labeled_path: str = "sentiment_evaluation_labeled.csv",
    results_path: str = "company_sentiment_results_v2.csv",
) -> Tuple[dict, pd.DataFrame]:
    """
    IMPORTANT: this is DEVELOPMENT evaluation, not final holdout evaluation.
    """
    from sklearn.metrics import (
        accuracy_score, confusion_matrix, f1_score,
        precision_recall_fscore_support,
    )

    labeled = base.read_table(Path(labeled_path))
    results = base.read_table(Path(results_path))

    if labeled.empty:
        raise FileNotFoundError(labeled_path)
    if results.empty:
        raise FileNotFoundError(results_path)

    merged = labeled.merge(
        results[[
            "news_id", "security_id", "sentiment_label_v2",
            "decision_source", "rule_positive_reasons",
            "rule_negative_reasons", "positive_prob", "negative_prob", "neutral_prob",
        ]].drop_duplicates(["news_id", "security_id"], keep="last"),
        on=["news_id", "security_id"],
        how="left",
        validate="many_to_one",
    )

    y_true = merged["manual_sentiment_label"].astype(str).str.upper().str.strip()
    y_pred = merged["sentiment_label_v2"].astype(str).str.upper().str.strip()
    labels = ["POSITIVE", "NEGATIVE", "NEUTRAL"]

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro"))
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    metrics = {
        "evaluation_type": "DEVELOPMENT_SET_ONLY_NOT_FINAL_HOLDOUT",
        "sample_size": int(len(merged)),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": {
            label: {
                "precision": round(float(p[i]), 4),
                "recall": round(float(r[i]), 4),
                "f1": round(float(f[i]), 4),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
        "confusion_matrix": cm.tolist(),
    }

    merged["correct"] = (y_true == y_pred).astype(int)
    merged.to_csv(
        "sentiment_v2_development_error_analysis.csv",
        index=False,
        encoding="utf-8-sig",
    )
    Path("sentiment_v2_development_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=" * 80)
    print("04 v2 DEVELOPMENT EVALUATION — NOT FINAL HOLDOUT")
    print("=" * 80)
    print(f"Accuracy: {accuracy:.1%}")
    print(f"Macro-F1: {macro_f1:.1%}")
    for label in labels:
        m = metrics["per_class"][label]
        print(
            f"{label:8s} P={m['precision']:.3f} "
            f"R={m['recall']:.3f} F1={m['f1']:.3f} n={m['support']}"
        )
    print("Confusion matrix:", labels)
    print(np.array(cm))
    print("=" * 80)

    return metrics, merged


def build_final_blind_holdout(
    prior_labeled_path: str = "sentiment_evaluation_labeled.csv",
    results_path: str = "company_sentiment_results_v2.csv",
    sample_size: int = 50,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create a NEW blind evaluation set.

    Leakage control:
    - exclude every group_id present in the old 75-pair v1 development labels;
    - do not expose v2 predictions in the blind file;
    - lock predictions separately.
    """
    prior = base.read_table(Path(prior_labeled_path))
    results = base.read_table(Path(results_path))

    if prior.empty:
        raise FileNotFoundError(prior_labeled_path)
    if results.empty:
        raise FileNotFoundError(results_path)

    dev_groups = set(prior["group_id"].astype(str))
    pool = results[
        ~results["group_id"].astype(str).isin(dev_groups)
    ].copy()

    # One pair per group first for independence; then allow an extra company-pair
    # from already-selected multi-company groups only if needed.
    primary_pool = pool.drop_duplicates("group_id", keep="first").copy()

    if len(primary_pool) < sample_size:
        raise RuntimeError(
            f"Only {len(primary_pool)} unseen groups remain after excluding the "
            f"v1 development groups. Collect a fresh news batch before final v2 evaluation."
        )

    # Stratify by v2 predicted label, but predictions remain hidden in blind output.
    selected_idx: List[int] = []
    quotas = {"POSITIVE": 18, "NEGATIVE": 12, "NEUTRAL": 20}

    for offset, (label, quota) in enumerate(quotas.items(), 1):
        frame = primary_pool[
            primary_pool["sentiment_label_v2"].eq(label)
        ]
        if frame.empty:
            continue
        take = min(quota, len(frame))
        selected_idx.extend(
            frame.sample(n=take, random_state=SEED + offset).index.tolist()
        )

    selected_idx = list(dict.fromkeys(selected_idx))
    if len(selected_idx) < sample_size:
        remain = primary_pool.loc[~primary_pool.index.isin(selected_idx)]
        take = min(sample_size - len(selected_idx), len(remain))
        selected_idx.extend(
            remain.sample(n=take, random_state=SEED + 99).index.tolist()
        )

    sample = primary_pool.loc[selected_idx[:sample_size]].copy().reset_index(drop=True)
    sample.insert(
        0, "eval_id",
        [f"SENT_V2_HOLDOUT_{i:03d}" for i in range(1, len(sample) + 1)]
    )

    blind = sample[[
        "eval_id", "news_id", "group_id", "security_id", "company_name", "stock_code",
        "source", "published_datetime", "title", "sentiment_context",
        "target_classification",
    ]].copy()
    blind["manual_sentiment_label"] = ""
    blind["manual_confidence"] = ""
    blind["annotation_notes"] = ""

    locked = sample[[
        "eval_id", "news_id", "group_id", "security_id",
        "sentiment_label_v2", "sentiment_score_v2",
        "sentiment_confidence_v2", "decision_source",
    ]].copy()

    base.atomic_csv(blind, Path("sentiment_v2_final_holdout_blind.csv"))
    base.atomic_csv(locked, Path("sentiment_v2_final_holdout_predictions_LOCKED.csv"))

    manifest = {
        "protocol": "V2_GROUP_DISJOINT_BLIND_HOLDOUT",
        "development_groups_excluded": len(dev_groups),
        "holdout_rows": len(blind),
        "holdout_unique_groups": int(blind["group_id"].nunique()),
        "important": (
            "Do not inspect LOCKED predictions before manual annotation. "
            "If this holdout is used to tune v2, it is no longer a final holdout."
        ),
    }
    Path("sentiment_v2_final_holdout_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("=" * 80)
    print("NEW v2 BLIND HOLDOUT CREATED")
    print("=" * 80)
    print("Rows:", len(blind))
    print("Unique groups:", blind["group_id"].nunique())
    print("Development groups excluded:", len(dev_groups))
    print("Upload: sentiment_v2_final_holdout_blind.csv")
    print("DO NOT OPEN: sentiment_v2_final_holdout_predictions_LOCKED.csv")
    print("=" * 80)

    return blind, locked


def score_final_holdout(
    labeled_path: str = "sentiment_v2_final_holdout_labeled.csv",
    locked_path: str = "sentiment_v2_final_holdout_predictions_LOCKED.csv",
) -> Tuple[dict, pd.DataFrame]:
    from sklearn.metrics import (
        accuracy_score, confusion_matrix, f1_score,
        precision_recall_fscore_support,
    )

    labeled = base.read_table(Path(labeled_path))
    locked = base.read_table(Path(locked_path))

    if labeled.empty:
        raise FileNotFoundError(labeled_path)
    if locked.empty:
        raise FileNotFoundError(locked_path)

    manual = labeled["manual_sentiment_label"].astype(str).str.upper().str.strip()
    valid = {"POSITIVE", "NEGATIVE", "NEUTRAL"}
    if (~manual.isin(valid)).any():
        raise ValueError("All final holdout rows must be labeled POSITIVE/NEGATIVE/NEUTRAL.")

    merged = labeled.merge(
        locked[["eval_id", "news_id", "security_id", "sentiment_label_v2"]],
        on=["eval_id", "news_id", "security_id"],
        how="left",
        validate="one_to_one",
    )

    y_true = merged["manual_sentiment_label"].str.upper()
    y_pred = merged["sentiment_label_v2"].str.upper()
    labels = ["POSITIVE", "NEGATIVE", "NEUTRAL"]

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro"))
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    metrics = {
        "evaluation_type": "FINAL_GROUP_DISJOINT_BLIND_HOLDOUT",
        "sample_size": int(len(merged)),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": {
            label: {
                "precision": round(float(p[i]), 4),
                "recall": round(float(r[i]), 4),
                "f1": round(float(f[i]), 4),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
        "confusion_matrix": cm.tolist(),
    }

    merged["correct"] = (y_true == y_pred).astype(int)
    merged.to_csv(
        "sentiment_v2_final_holdout_error_analysis.csv",
        index=False,
        encoding="utf-8-sig",
    )
    Path("sentiment_v2_final_holdout_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("=" * 80)
    print("04 v2 FINAL HOLDOUT")
    print("=" * 80)
    print(f"Accuracy: {accuracy:.1%}")
    print(f"Macro-F1: {macro_f1:.1%}")
    for label in labels:
        m = metrics["per_class"][label]
        print(
            f"{label:8s} P={m['precision']:.3f} "
            f"R={m['recall']:.3f} F1={m['f1']:.3f} n={m['support']}"
        )
    print(np.array(cm))
    print("=" * 80)

    return metrics, merged
