from __future__ import annotations

"""
Stage 04 fast cached wrapper for company_sentiment_pipeline_v2.py
================================================================

Performance-only wrapper. It does NOT change the target-specific sentiment
methodology, FinBERT model, financial-event rules, 70/30 hybrid score, labels,
or output format.

The production v2 pipeline rebuilds every row on each refresh and therefore
re-runs FinBERT on all evidence texts. This wrapper preserves the v2 pipeline
but adds a persistent exact-text FinBERT inference cache. Existing
sentiment_evidence_v2.csv output is used to seed the cache when available, so
most historical texts can be reused immediately. Only previously unseen exact
model_text values are sent through FinBERT.
"""

import argparse
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import pandas as pd

import company_sentiment_pipeline_v2 as v2

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "data" / "checkpoints" / "stage04_finbert_cache_v1"
CACHE_DB = CACHE_DIR / "finbert_text_cache.sqlite"
STATUS_JSON = CACHE_DIR / "status.json"
MODEL_NAME = str(getattr(v2, "MODEL_NAME", "ProsusAI/finbert"))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def text_hash(text: str) -> str:
    raw = (MODEL_NAME + "\0" + str(text)).encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest()


def connect_cache() -> sqlite3.Connection:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CACHE_DB, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS finbert_cache (
            model_name TEXT NOT NULL,
            text_hash TEXT NOT NULL,
            model_text TEXT NOT NULL,
            positive REAL NOT NULL,
            negative REAL NOT NULL,
            neutral REAL NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (model_name, text_hash)
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_finbert_cache_model ON finbert_cache(model_name)"
    )
    conn.commit()
    return conn


def valid_probs(p: float, n: float, u: float) -> bool:
    try:
        vals = [float(p), float(n), float(u)]
    except Exception:
        return False
    if any(x < 0.0 or x > 1.0 for x in vals):
        return False
    total = sum(vals)
    return 0.97 <= total <= 1.03


def seed_from_existing_evidence(conn: sqlite3.Connection) -> int:
    """Seed exact FinBERT outputs from the latest already-produced v2 evidence."""
    candidates = [
        ROOT / "data" / "latest" / "sentiment_evidence_v2.csv",
        ROOT / "sentiment_evidence_v2.csv",
    ]
    inserted = 0
    seen_paths = set()
    for path in candidates:
        try:
            resolved = str(path.resolve())
            if resolved in seen_paths or not path.exists():
                continue
            seen_paths.add(resolved)
            df = pd.read_csv(
                path,
                usecols=lambda c: c in {
                    "model_text", "positive_prob", "negative_prob", "neutral_prob"
                },
                low_memory=False,
            )
        except Exception:
            continue
        needed = {"model_text", "positive_prob", "negative_prob", "neutral_prob"}
        if not needed.issubset(df.columns):
            continue
        rows = []
        for row in df.itertuples(index=False):
            text = str(getattr(row, "model_text", ""))
            if not text.strip():
                continue
            try:
                p = float(getattr(row, "positive_prob"))
                n = float(getattr(row, "negative_prob"))
                u = float(getattr(row, "neutral_prob"))
            except Exception:
                continue
            if not valid_probs(p, n, u):
                continue
            rows.append((MODEL_NAME, text_hash(text), text, p, n, u, utc_now()))
        if rows:
            before = conn.total_changes
            conn.executemany(
                """
                INSERT OR IGNORE INTO finbert_cache
                (model_name, text_hash, model_text, positive, negative, neutral, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
            inserted += conn.total_changes - before
    return int(inserted)


def fetch_cached(conn: sqlite3.Connection, hashes: List[str]) -> Dict[str, dict]:
    if not hashes:
        return {}
    out: Dict[str, dict] = {}
    unique = list(dict.fromkeys(hashes))
    # Stay safely below SQLite's variable limit.
    for i in range(0, len(unique), 700):
        chunk = unique[i:i + 700]
        marks = ",".join("?" for _ in chunk)
        sql = (
            "SELECT text_hash, model_text, positive, negative, neutral "
            f"FROM finbert_cache WHERE model_name=? AND text_hash IN ({marks})"
        )
        for h, text, p, n, u in conn.execute(sql, [MODEL_NAME, *chunk]):
            out[str(h)] = {
                "model_text": str(text),
                "positive": float(p),
                "negative": float(n),
                "neutral": float(u),
            }
    return out


def main(clear_cache: bool = False) -> int:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if clear_cache and CACHE_DB.exists():
        CACHE_DB.unlink()

    conn = connect_cache()
    seeded = seed_from_existing_evidence(conn)
    existing_before = int(
        conn.execute(
            "SELECT COUNT(*) FROM finbert_cache WHERE model_name=?", (MODEL_NAME,)
        ).fetchone()[0]
    )

    OriginalScorer = v2.base.FinBERTScorer
    stats = {
        "runner": "STAGE04_DAILY_FAST_CACHED_SENTIMENT_V1",
        "methodology_changed": False,
        "model_name": MODEL_NAME,
        "started_at": utc_now(),
        "seeded_from_existing_evidence": seeded,
        "cache_rows_before": existing_before,
        "requested_texts": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "unique_new_texts_scored": 0,
    }

    class CachedFinBERTScorer:
        """Lazy proxy: load FinBERT only when an exact text is not cached."""

        def __init__(self, config):
            self.config = config
            self._inner = None

        def score_texts(self, texts):
            texts = [str(x) for x in texts]
            stats["requested_texts"] += len(texts)
            hashes = [text_hash(t) for t in texts]
            cached = fetch_cached(conn, hashes)

            # Verify the exact text as well as the SHA-256 key before reuse.
            result_by_hash: Dict[str, dict] = {}
            missing_order: List[str] = []
            missing_text_by_hash: Dict[str, str] = {}
            for h, text in zip(hashes, texts):
                rec = cached.get(h)
                if rec is not None and rec.get("model_text") == text:
                    result_by_hash[h] = {
                        "positive": rec["positive"],
                        "negative": rec["negative"],
                        "neutral": rec["neutral"],
                    }
                    stats["cache_hits"] += 1
                else:
                    stats["cache_misses"] += 1
                    if h not in missing_text_by_hash:
                        missing_text_by_hash[h] = text
                        missing_order.append(h)

            if missing_order:
                # Only now pay the model-load cost.
                self._inner = OriginalScorer(self.config)
                missing_texts = [missing_text_by_hash[h] for h in missing_order]
                fresh = self._inner.score_texts(missing_texts)
                rows = []
                for h, text, prob in zip(missing_order, missing_texts, fresh):
                    rec = {
                        "positive": float(prob["positive"]),
                        "negative": float(prob["negative"]),
                        "neutral": float(prob["neutral"]),
                    }
                    result_by_hash[h] = rec
                    rows.append(
                        (
                            MODEL_NAME, h, text,
                            rec["positive"], rec["negative"], rec["neutral"], utc_now(),
                        )
                    )
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO finbert_cache
                    (model_name, text_hash, model_text, positive, negative, neutral, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                conn.commit()
                stats["unique_new_texts_scored"] += len(missing_order)

            return [result_by_hash[h] for h in hashes]

    # Patch only inside this worker process. v2's rules, hybrid logic and output
    # persistence remain exactly the production implementation.
    v2.base.FinBERTScorer = CachedFinBERTScorer

    print("=" * 80, flush=True)
    print("STAGE 04 - FAST CACHED TARGET-SPECIFIC SENTIMENT v1", flush=True)
    print("Methodology       : UNCHANGED (production v2)", flush=True)
    print(f"FinBERT model     : {MODEL_NAME}", flush=True)
    print(f"Cache rows before : {existing_before}", flush=True)
    print(f"Seeded this run   : {seeded}", flush=True)
    print("Only unseen exact FinBERT model_text values will be inferred.", flush=True)
    print("=" * 80, flush=True)

    try:
        result = v2.run_company_sentiment_v2()
        stats["status"] = "SUCCESS"
        stats["completed_at"] = utc_now()
        stats["output_rows"] = int(len(result.get("results", pd.DataFrame())))
        stats["cache_rows_after"] = int(
            conn.execute(
                "SELECT COUNT(*) FROM finbert_cache WHERE model_name=?", (MODEL_NAME,)
            ).fetchone()[0]
        )
        total = max(1, stats["requested_texts"])
        stats["cache_hit_rate"] = round(stats["cache_hits"] / total, 4)
        STATUS_JSON.write_text(json.dumps(stats, indent=2), encoding="utf-8")

        print("\n" + "=" * 80, flush=True)
        print("STAGE 04 FAST CACHED SENTIMENT COMPLETED", flush=True)
        print(f"Requested texts   : {stats['requested_texts']}", flush=True)
        print(f"Cache hits        : {stats['cache_hits']}", flush=True)
        print(f"Cache misses      : {stats['cache_misses']}", flush=True)
        print(f"New unique scored : {stats['unique_new_texts_scored']}", flush=True)
        print(f"Cache hit rate    : {stats['cache_hit_rate']:.1%}", flush=True)
        print("=" * 80, flush=True)
        return 0
    except Exception as exc:
        stats["status"] = "FAILED"
        stats["completed_at"] = utc_now()
        stats["error"] = repr(exc)
        STATUS_JSON.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        raise
    finally:
        try:
            conn.close()
        except Exception:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Delete only the performance cache and recompute FinBERT. Methodology is unchanged.",
    )
    args = parser.parse_args()
    raise SystemExit(main(clear_cache=args.clear_cache))
