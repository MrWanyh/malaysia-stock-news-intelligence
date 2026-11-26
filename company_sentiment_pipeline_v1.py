"""
04 Company-Specific Financial Sentiment Analysis v1
===================================================

Frozen upstream:
    03 News -> Bursa Company Matching v4.6.3

Default model:
    ProsusAI/finbert

Core principle:
    Sentiment is calculated PER news-company pair, using the target-specific
    `sentiment_context` already created by 03. The same article may therefore
    receive different sentiment labels for different companies.

Important temporal rule:
    This module does NOT aggregate later update articles back into an earlier
    group event. Article-level timestamps are preserved to avoid look-ahead
    leakage before 05 price-reaction analysis.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.0"
MODEL_NAME = "ProsusAI/finbert"
MODEL_REVISION = "default"
SEED = 20260808

OUTPUT_FILENAMES = {
    "company_sentiment_results": "company_sentiment_results.csv",
    "sentiment_evidence": "sentiment_evidence.csv",
    "sentiment_review_queue": "sentiment_review_queue.csv",
    "sentiment_evaluation_blind": "sentiment_evaluation_blind.csv",
}

POSITIVE_EVENT_TERMS = {
    "profit", "profits", "earnings", "revenue", "contract", "contracts", "win", "wins",
    "won", "secure", "secures", "secured", "award", "awarded", "dividend", "upgrade",
    "upgrades", "growth", "grows", "record", "rebound", "recovery", "surge", "rises",
    "higher", "launch", "expansion", "acquisition", "acquires",
}
NEGATIVE_EVENT_TERMS = {
    "loss", "losses", "downgrade", "downgrades", "lawsuit", "litigation", "probe",
    "investigation", "penalty", "fine", "decline", "falls", "lower", "slump", "cuts",
    "cut", "dispute", "default", "warning", "weak", "weaker",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_hash(value: str, length: int = 14) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest().upper()[:length]


def normalize_space(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return re.sub(r"\s+", " ", str(value)).strip()


def to_int(value: object, default: int = 0) -> int:
    try:
        return int(float(normalize_space(value) or default))
    except Exception:
        return default


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception:
        return pd.read_excel(path, dtype=str, keep_default_na=False)


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


@dataclass
class SentimentConfig:
    project_root: str = "."
    model_name: str = MODEL_NAME
    model_revision: str = MODEL_REVISION
    batch_size: int = 16
    max_length: int = 512
    low_confidence_threshold: float = 0.55
    evaluation_sample_size: int = 75

    def root(self) -> Path:
        return Path(self.project_root).resolve()

    @property
    def latest_dir(self) -> Path:
        return self.root() / "data" / "latest"

    @property
    def archive_dir(self) -> Path:
        return self.root() / "data" / "archive"

    @property
    def master_dir(self) -> Path:
        return self.root() / "data" / "master"

    @property
    def database_path(self) -> Path:
        return self.root() / "data" / "database" / "stock_intelligence.db"

    @property
    def input_candidates(self) -> List[Path]:
        return [
            self.root() / "news_company_matches.csv",
            self.latest_dir / "news_company_matches.csv",
            self.master_dir / "news_company_matches_master.csv",
        ]


def load_04_input(config: SentimentConfig) -> Tuple[pd.DataFrame, Path]:
    source = next((p for p in config.input_candidates if p.exists()), None)
    if source is None:
        raise FileNotFoundError(
            "news_company_matches.csv was not found. "
            "Run frozen 03 v4.6.3 first."
        )

    df = read_table(source)
    required = {
        "news_id", "group_id", "security_id", "company_name", "stock_code",
        "title", "match_origin", "sentiment_eligible", "sentiment_context",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            "03 input is missing required columns: " + ", ".join(sorted(missing))
        )

    for col in [
        "summary", "matched_sentences", "matched_aliases", "source", "url",
        "published_datetime", "article_role", "relation_to_primary",
        "target_classification", "match_tier", "match_score", "sector", "subsector",
        "market", "listing_status", "ipo_status", "yahoo_ticker",
        "downstream_target_eligible", "article_price_candidate", "article_context",
    ]:
        if col not in df.columns:
            df[col] = ""

    eligible = df[
        df["match_origin"].astype(str).eq("DIRECT")
        & pd.to_numeric(df["sentiment_eligible"], errors="coerce").fillna(0).astype(int).eq(1)
    ].copy()

    if "downstream_target_eligible" in eligible.columns:
        eligible = eligible[
            pd.to_numeric(
                eligible["downstream_target_eligible"], errors="coerce"
            ).fillna(0).astype(int).eq(1)
        ].copy()

    eligible = eligible.drop_duplicates(
        ["news_id", "security_id"], keep="last"
    ).reset_index(drop=True)

    if eligible.empty:
        raise RuntimeError("03 produced no DIRECT sentiment-eligible news-company pairs.")

    return eligible, source


def split_evidence(row: pd.Series) -> List[str]:
    candidates: List[str] = []

    context = normalize_space(row.get("sentiment_context", ""))
    if context:
        candidates.extend(
            normalize_space(x)
            for x in re.split(r"\s*\|\|\s*", context)
            if normalize_space(x)
        )

    if not candidates:
        matched = normalize_space(row.get("matched_sentences", ""))
        if matched:
            candidates.extend(
                normalize_space(x)
                for x in re.split(r"\s*\|\|\s*", matched)
                if normalize_space(x)
            )

    if not candidates:
        title = normalize_space(row.get("title", ""))
        summary = normalize_space(row.get("summary", ""))
        fallback = normalize_space(f"{title}. {summary}")
        if fallback:
            candidates.append(fallback)

    # Stable de-duplication.
    seen = set()
    out = []
    for item in candidates:
        key = re.sub(r"[^a-z0-9]+", " ", item.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(item)
    return out[:8]


def evidence_quality(row: pd.Series, chunks: Sequence[str]) -> str:
    if not chunks:
        return "INSUFFICIENT"
    total_len = sum(len(c) for c in chunks)
    mentions = to_int(row.get("direct_mention_count", 1), 1)
    context = normalize_space(row.get("article_context", "")).upper()

    if total_len < 40:
        return "LOW"
    if context == "STOCK_LIST" and total_len < 120:
        return "LOW"
    if total_len >= 140 and mentions >= 1:
        return "HIGH"
    return "MEDIUM"


class FinBERTScorer:
    def __init__(self, config: SentimentConfig):
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except Exception as exc:
            raise RuntimeError(
                "Missing AI dependencies. Run: py -m pip install -r requirements_04_v1.txt"
            ) from exc

        self.torch = torch
        self.AutoTokenizer = AutoTokenizer
        self.AutoModel = AutoModelForSequenceClassification
        self.config = config

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = self.AutoTokenizer.from_pretrained(
            config.model_name,
            revision=None if config.model_revision == "default" else config.model_revision,
        )
        self.model = self.AutoModel.from_pretrained(
            config.model_name,
            revision=None if config.model_revision == "default" else config.model_revision,
        )
        self.model.to(self.device)
        self.model.eval()

        self.label_map = {
            int(k): str(v).lower()
            for k, v in self.model.config.id2label.items()
        }
        supported = set(self.label_map.values())
        if not {"positive", "negative", "neutral"}.issubset(supported):
            raise RuntimeError(
                f"Unexpected FinBERT labels: {self.label_map}. "
                "Expected positive / negative / neutral."
            )

    def score_texts(self, texts: Sequence[str]) -> List[Dict[str, float]]:
        torch = self.torch
        results: List[Dict[str, float]] = []
        bs = max(1, int(self.config.batch_size))

        for start in range(0, len(texts), bs):
            batch = list(texts[start:start + bs])
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.config.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.no_grad():
                logits = self.model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()

            for vec in probs:
                mapped = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
                for idx, prob in enumerate(vec):
                    label = self.label_map.get(idx, "").lower()
                    if label in mapped:
                        mapped[label] = float(prob)
                results.append(mapped)

        return results


def build_evidence_table(input_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[int, List[int]]]:
    rows = []
    row_to_evidence: Dict[int, List[int]] = {}

    for row_idx, row in input_df.iterrows():
        chunks = split_evidence(row)
        row_to_evidence[row_idx] = []

        for chunk_idx, chunk in enumerate(chunks):
            evidence_id = f"EVID_{stable_hash(f'{row.news_id}|{row.security_id}|{chunk_idx}|{chunk}')}"
            # Prefixing the target explicitly makes the inference target-aware while
            # preserving 03's target-specific context window.
            model_text = normalize_space(
                f"Target company: {row.get('company_name','')}. "
                f"Headline: {row.get('title','')}. "
                f"Evidence: {chunk}"
            )
            evidence_pos = len(rows)
            row_to_evidence[row_idx].append(evidence_pos)
            rows.append({
                "evidence_id": evidence_id,
                "input_row_index": row_idx,
                "news_id": row.get("news_id", ""),
                "group_id": row.get("group_id", ""),
                "security_id": row.get("security_id", ""),
                "company_name": row.get("company_name", ""),
                "stock_code": row.get("stock_code", ""),
                "evidence_chunk_index": chunk_idx,
                "evidence_text": chunk,
                "model_text": model_text,
            })

    return pd.DataFrame(rows), row_to_evidence


def aggregate_company_sentiment(
    input_df: pd.DataFrame,
    evidence_df: pd.DataFrame,
    row_to_evidence: Dict[int, List[int]],
    config: SentimentConfig,
    run_id: str,
) -> pd.DataFrame:
    rows = []

    for row_idx, row in input_df.iterrows():
        indices = row_to_evidence.get(row_idx, [])
        chunks = split_evidence(row)
        quality = evidence_quality(row, chunks)

        if not indices:
            probs = {"positive": 0.0, "negative": 0.0, "neutral": 1.0}
            chunk_labels = ["neutral"]
            status = "INSUFFICIENT_EVIDENCE"
        else:
            subset = evidence_df.iloc[indices]
            probs = {
                label: float(subset[f"{label}_prob"].astype(float).mean())
                for label in ["positive", "negative", "neutral"]
            }
            chunk_labels = subset["chunk_label"].astype(str).str.lower().tolist()
            status = "READY"

        ordered = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        best_label, confidence = ordered[0]
        second_prob = ordered[1][1]
        margin = float(confidence - second_prob)
        mixed = int("positive" in chunk_labels and "negative" in chunk_labels)
        score = float(probs["positive"] - probs["negative"])

        if quality == "INSUFFICIENT":
            status = "INSUFFICIENT_EVIDENCE"
        elif mixed:
            status = "MIXED_SIGNAL"
        elif confidence < config.low_confidence_threshold:
            status = "LOW_CONFIDENCE"

        review_required = int(
            status in {"INSUFFICIENT_EVIDENCE", "MIXED_SIGNAL", "LOW_CONFIDENCE"}
            or quality == "LOW"
        )

        out = row.to_dict()
        out.update({
            "sentiment_run_id": run_id,
            "sentiment_id": "SENT_" + stable_hash(
                f"{run_id}|{row.get('news_id','')}|{row.get('security_id','')}"
            ),
            "model_name": config.model_name,
            "model_revision": config.model_revision,
            "sentiment_label": best_label.upper(),
            "sentiment_score": round(score, 6),
            "positive_prob": round(probs["positive"], 6),
            "negative_prob": round(probs["negative"], 6),
            "neutral_prob": round(probs["neutral"], 6),
            "sentiment_confidence": round(float(confidence), 6),
            "sentiment_margin": round(margin, 6),
            "mixed_signal": mixed,
            "evidence_chunk_count": len(indices),
            "sentiment_evidence_quality": quality,
            "sentiment_status": status,
            "manual_review_required": review_required,
            # Keep the row usable for 05 unless evidence is genuinely absent.
            # 05 should also carry confidence/probabilities as features.
            "sentiment_usable_05": int(status != "INSUFFICIENT_EVIDENCE"),
            "scored_at": utc_now(),
        })
        rows.append(out)

    return pd.DataFrame(rows)


def build_blind_evaluation_sample(
    results: pd.DataFrame,
    sample_size: int = 75,
    seed: int = SEED,
) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()

    sample_size = min(int(sample_size), len(results))
    x = results.copy()
    x["_review"] = pd.to_numeric(
        x["manual_review_required"], errors="coerce"
    ).fillna(0).astype(int)

    # Mild stratification by predicted class + review status, while keeping the
    # file BLIND by not exporting prediction columns.
    selected_idx: List[int] = []
    strata = [
        ("POSITIVE", 0), ("NEGATIVE", 0), ("NEUTRAL", 0),
        ("POSITIVE", 1), ("NEGATIVE", 1), ("NEUTRAL", 1),
    ]
    per = max(1, sample_size // len(strata))

    for offset, (label, review) in enumerate(strata):
        frame = x[
            x["sentiment_label"].eq(label)
            & x["_review"].eq(review)
        ]
        if frame.empty:
            continue
        take = min(per, len(frame))
        selected_idx.extend(
            frame.sample(n=take, random_state=seed + offset).index.tolist()
        )

    selected_idx = list(dict.fromkeys(selected_idx))
    if len(selected_idx) < sample_size:
        remain = x.loc[~x.index.isin(selected_idx)]
        take = min(sample_size - len(selected_idx), len(remain))
        if take:
            selected_idx.extend(
                remain.sample(n=take, random_state=seed + 99).index.tolist()
            )

    sample = x.loc[selected_idx[:sample_size]].copy().reset_index(drop=True)
    sample.insert(0, "eval_id", [f"SENT_EVAL_{i:03d}" for i in range(1, len(sample) + 1)])

    sample["manual_sentiment_label"] = ""
    sample["manual_confidence"] = ""
    sample["annotation_notes"] = ""

    blind_cols = [
        "eval_id", "news_id", "group_id", "security_id", "company_name", "stock_code",
        "source", "published_datetime", "title", "sentiment_context",
        "target_classification", "manual_sentiment_label",
        "manual_confidence", "annotation_notes",
    ]
    return sample[[c for c in blind_cols if c in sample.columns]]


def upsert_master(results: pd.DataFrame, config: SentimentConfig) -> pd.DataFrame:
    master_path = config.master_dir / "company_sentiment_master.csv"
    config.master_dir.mkdir(parents=True, exist_ok=True)

    current = read_table(master_path)
    now = utc_now()

    incoming = results.copy()
    incoming["first_scored_at"] = now
    incoming["last_scored_at"] = now
    incoming["score_count"] = 1

    if current.empty:
        merged = incoming
    else:
        key_cols = ["news_id", "security_id", "model_name", "model_revision"]
        current = current.copy()
        for col in ["first_scored_at", "last_scored_at", "score_count"]:
            if col not in current.columns:
                current[col] = "" if col != "score_count" else 1

        current_key = current[key_cols].astype(str).agg("|".join, axis=1)
        incoming_key = incoming[key_cols].astype(str).agg("|".join, axis=1)
        incoming_map = dict(zip(incoming_key, incoming.index))

        keep = []
        for idx, key in zip(current.index, current_key):
            if key not in incoming_map:
                keep.append(current.loc[idx].to_dict())
                continue
            inc = incoming.loc[incoming_map[key]].copy()
            inc["first_scored_at"] = normalize_space(current.loc[idx].get("first_scored_at", "")) or now
            inc["score_count"] = to_int(current.loc[idx].get("score_count", 1), 1) + 1
            inc["last_scored_at"] = now
            keep.append(inc.to_dict())

        existing_keys = set(current_key)
        for idx, key in zip(incoming.index, incoming_key):
            if key not in existing_keys:
                keep.append(incoming.loc[idx].to_dict())

        merged = pd.DataFrame(keep)

    atomic_csv(merged, master_path)
    return merged


def save_database(
    results: pd.DataFrame,
    evidence: pd.DataFrame,
    meta: dict,
    config: SentimentConfig,
) -> None:
    config.database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(config.database_path) as conn:
        results.to_sql(
            "news_company_sentiment", conn, if_exists="append", index=False
        )
        evidence.to_sql(
            "sentiment_evidence", conn, if_exists="append", index=False
        )
        pd.DataFrame([{
            "sentiment_run_id": meta["sentiment_run_id"],
            "schema_version": meta["schema_version"],
            "model_name": meta["model_name"],
            "model_revision": meta["model_revision"],
            "started_at": meta["started_at"],
            "completed_at": meta["completed_at"],
            "input_rows": meta["input_rows"],
            "output_rows": meta["output_rows"],
            "review_rows": meta["review_rows"],
        }]).to_sql(
            "sentiment_runs", conn, if_exists="append", index=False
        )


def run_company_sentiment(config: Optional[SentimentConfig] = None) -> dict:
    config = config or SentimentConfig()
    started_at = utc_now()
    run_id = "SENTRUN_" + stable_hash(started_at, 12)

    input_df, input_path = load_04_input(config)
    evidence_df, row_to_evidence = build_evidence_table(input_df)

    if evidence_df.empty:
        raise RuntimeError("No target-specific evidence could be built from the 03 input.")

    print("=" * 78)
    print("04 Company-Specific Financial Sentiment v1")
    print("=" * 78)
    print("Frozen upstream matcher: 03 v4.6.3")
    print("Input:", input_path)
    print("Eligible news-company pairs:", len(input_df))
    print("Evidence chunks:", len(evidence_df))
    print("Model:", config.model_name)
    print("Loading model. First run may download model files...")
    print("=" * 78)

    scorer = FinBERTScorer(config)
    probs = scorer.score_texts(evidence_df["model_text"].astype(str).tolist())

    evidence_df["positive_prob"] = [p["positive"] for p in probs]
    evidence_df["negative_prob"] = [p["negative"] for p in probs]
    evidence_df["neutral_prob"] = [p["neutral"] for p in probs]
    evidence_df["chunk_label"] = [
        max(p.items(), key=lambda kv: kv[1])[0].upper()
        for p in probs
    ]
    evidence_df["chunk_confidence"] = [
        max(p.values()) for p in probs
    ]
    evidence_df["sentiment_run_id"] = run_id
    evidence_df["model_name"] = config.model_name
    evidence_df["model_revision"] = config.model_revision

    results = aggregate_company_sentiment(
        input_df, evidence_df, row_to_evidence, config, run_id
    )

    review = results[
        pd.to_numeric(
            results["manual_review_required"], errors="coerce"
        ).fillna(0).astype(int).eq(1)
    ].copy()

    blind_eval = build_blind_evaluation_sample(
        results,
        sample_size=config.evaluation_sample_size,
        seed=SEED,
    )

    completed_at = utc_now()
    meta = {
        "schema_version": SCHEMA_VERSION,
        "sentiment_run_id": run_id,
        "started_at": started_at,
        "completed_at": completed_at,
        "model_name": config.model_name,
        "model_revision": config.model_revision,
        "input_path": str(input_path),
        "input_rows": int(len(input_df)),
        "evidence_chunks": int(len(evidence_df)),
        "output_rows": int(len(results)),
        "review_rows": int(len(review)),
        "positive_rows": int(results["sentiment_label"].eq("POSITIVE").sum()),
        "negative_rows": int(results["sentiment_label"].eq("NEGATIVE").sum()),
        "neutral_rows": int(results["sentiment_label"].eq("NEUTRAL").sum()),
        "usable_for_05": int(
            pd.to_numeric(results["sentiment_usable_05"], errors="coerce")
            .fillna(0).astype(int).sum()
        ),
        "evaluation_sample_rows": int(len(blind_eval)),
        "temporal_note": (
            "Article-level publication time is preserved. Later update articles are "
            "not aggregated backwards into earlier events."
        ),
    }

    outputs = {
        "company_sentiment_results": results,
        "sentiment_evidence": evidence_df,
        "sentiment_review_queue": review,
        "sentiment_evaluation_blind": blind_eval,
    }

    config.latest_dir.mkdir(parents=True, exist_ok=True)
    config.archive_dir.mkdir(parents=True, exist_ok=True)

    for name, filename in OUTPUT_FILENAMES.items():
        atomic_csv(outputs[name], config.root() / filename)
        atomic_csv(outputs[name], config.latest_dir / filename)
        atomic_csv(
            outputs[name],
            config.archive_dir / f"{run_id}_{filename}",
        )

    upsert_master(results, config)
    save_database(results, evidence_df, meta, config)

    (config.latest_dir / "sentiment_run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("04 completed.")
    print(f"- News-company sentiment rows: {len(results)}")
    print(f"- POSITIVE: {meta['positive_rows']}")
    print(f"- NEGATIVE: {meta['negative_rows']}")
    print(f"- NEUTRAL: {meta['neutral_rows']}")
    print(f"- Manual-review flags: {meta['review_rows']}")
    print(f"- Rows usable by 05: {meta['usable_for_05']}")
    print(f"- Blind evaluation rows: {meta['evaluation_sample_rows']}")
    print()
    print("IMPORTANT:")
    print("Do not use group-level future articles to score an earlier price event.")
    print("Use article publication time + probabilities/confidence in 05.")
    print("=" * 78)

    return {"meta": meta, "outputs": outputs}


def score_manual_evaluation(
    labeled_path: str = "sentiment_evaluation_labeled.csv",
    prediction_path: str = "company_sentiment_results.csv",
) -> Tuple[dict, pd.DataFrame]:
    from sklearn.metrics import (
        accuracy_score, classification_report, confusion_matrix, f1_score,
        precision_recall_fscore_support,
    )

    labeled = read_table(Path(labeled_path))
    pred = read_table(Path(prediction_path))

    if labeled.empty:
        raise FileNotFoundError(labeled_path)
    if pred.empty:
        raise FileNotFoundError(prediction_path)

    required = {
        "news_id", "security_id", "manual_sentiment_label"
    }
    missing = required - set(labeled.columns)
    if missing:
        raise ValueError(f"Labeled evaluation is missing columns: {sorted(missing)}")

    manual = labeled["manual_sentiment_label"].astype(str).str.upper().str.strip()
    valid_labels = {"POSITIVE", "NEGATIVE", "NEUTRAL"}
    invalid = ~manual.isin(valid_labels)
    if invalid.any():
        bad = labeled.loc[invalid, ["eval_id", "company_name", "title", "manual_sentiment_label"]]
        raise ValueError(
            "Every row must be labeled POSITIVE / NEGATIVE / NEUTRAL.\n"
            + bad.head(10).to_string(index=False)
        )

    merged = labeled.merge(
        pred[["news_id", "security_id", "sentiment_label"]].drop_duplicates(
            ["news_id", "security_id"], keep="last"
        ),
        on=["news_id", "security_id"],
        how="left",
        validate="many_to_one",
    )

    if merged["sentiment_label"].isna().any():
        raise ValueError("Some evaluation rows have no matching frozen prediction.")

    y_true = merged["manual_sentiment_label"].str.upper()
    y_pred = merged["sentiment_label"].str.upper()
    labels = ["POSITIVE", "NEGATIVE", "NEUTRAL"]

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro"))
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    metrics = {
        "sample_size": int(len(merged)),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "labels": labels,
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
    Path("sentiment_evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    merged.to_csv(
        "sentiment_evaluation_error_analysis.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("=" * 78)
    print("04 SENTIMENT EVALUATION")
    print("=" * 78)
    print(f"Accuracy: {accuracy:.1%}")
    print(f"Macro-F1: {macro_f1:.1%}")
    for label in labels:
        m = metrics["per_class"][label]
        print(
            f"{label:8s} P={m['precision']:.3f} "
            f"R={m['recall']:.3f} F1={m['f1']:.3f} n={m['support']}"
        )
    print("Confusion matrix order:", labels)
    print(np.array(cm))
    print("=" * 78)

    return metrics, merged


if __name__ == "__main__":
    run_company_sentiment()
