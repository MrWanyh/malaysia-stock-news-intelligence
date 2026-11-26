"""
News Grouping Pipeline v3
=========================
Incremental story grouping for daily financial-news monitoring.

The first v3 run automatically rebuilds groups from the historical article master so
old v2 grouping mistakes do not remain. Later runs process only new articles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SCHEMA_VERSION = "3.0"

SOURCE_PRIORITY = {
    "The Edge Malaysia": 3.0,
    "The Star Business": 2.4,
    "Bernama Business": 1.8,
}

MARKET_TERMS = {
    "bursa", "bursa malaysia", "fbm klci", "klci", "stock market", "local bourse",
    "market closes", "market opens", "market ends", "midday", "intraday",
}

UP_TERMS = {"higher", "rises", "rise", "gains", "gain", "up", "rebounds", "advance", "surges", "climbs"}
DOWN_TERMS = {"lower", "falls", "fall", "drops", "drop", "down", "declines", "slides", "slips", "plunges"}
MIXED_TERMS = {"mixed", "flat", "unchanged", "rangebound", "range-bound"}

EVENT_PHRASES = (
    "quarterly results", "net profit", "earnings", "revenue", "dividend", "loss",
    "contract", "order book", "acquisition", "disposal", "stake", "shareholder",
    "target price", "analyst", "coverage", "ipo", "listing", "main market",
    "ace market", "pn17", "gn3", "rights issue", "private placement", "takeover",
    "merger", "joint venture", "delisting", "suspended", "trading resume",
)

EVENT_TRIGGER_WORDS = {
    "wins", "secures", "bags", "launches", "posts", "reports", "records", "acquires",
    "acquisition", "sells", "disposes", "raises", "cuts", "expects", "forecast",
    "targets", "announces", "declares", "resumes", "suspends", "lists", "debuts",
    "earnings", "profit", "revenue", "contract", "ipo", "dividend", "stake",
}

STOP_WORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "from", "with",
    "by", "at", "as", "is", "are", "be", "this", "that", "its", "their", "after",
    "before", "amid", "over", "under", "new", "latest", "update", "business", "news",
    "malaysia", "malaysian", "bursa", "fbm", "klci", "market", "shares", "share",
    "stock", "higher", "lower", "rises", "falls", "ends", "opens", "closes",
}

OUTPUT_FILENAMES = {
    "similarity_results": "similarity_results.csv",
    "grouped_news": "grouped_news.csv",
    "primary_news": "primary_news.csv",
    "news_group_summary": "news_group_summary.csv",
    "news_group_updates": "news_group_updates.csv",
    "unprocessed_news_review": "unprocessed_news_review.csv",
}


@dataclass
class GroupingConfig:
    project_root: Path | str = Path(".")
    input_path: Optional[Path | str] = None
    include_review_articles: bool = True
    auto_rebuild_on_schema_change: bool = True
    force_rebuild: bool = False
    candidate_days_market: int = 2
    candidate_days_company: int = 21
    candidate_days_general: int = 7
    max_candidate_groups: int = 100
    save_database: bool = True
    lock_timeout_seconds: int = 7200

    def root(self) -> Path:
        return Path(self.project_root).resolve()

    @property
    def data_dir(self) -> Path:
        return self.root() / "data"

    @property
    def latest_dir(self) -> Path:
        return self.data_dir / "latest"

    @property
    def archive_dir(self) -> Path:
        return self.data_dir / "archive"

    @property
    def master_dir(self) -> Path:
        return self.data_dir / "master"

    @property
    def database_dir(self) -> Path:
        return self.data_dir / "database"

    @property
    def db_path(self) -> Path:
        return self.database_dir / "stock_intelligence.db"

    @property
    def article_master_path(self) -> Path:
        return self.master_dir / "collected_news_master.csv"

    @property
    def latest_collection_path(self) -> Path:
        return self.latest_dir / "collected_news.csv"

    @property
    def schema_path(self) -> Path:
        return self.master_dir / "news_grouping_schema.json"

    @property
    def lock_path(self) -> Path:
        return self.data_dir / ".news_grouping.lock"

    def master_path(self, name: str) -> Path:
        mapping = {
            "summary": "news_group_summary_master.csv",
            "members": "grouped_news_master.csv",
            "relations": "article_relations_master.csv",
            "updates": "news_group_updates_master.csv",
        }
        return self.master_dir / mapping[name]


# =============================================================================
# Helpers
# =============================================================================

def utc_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S%z")


def stable_hash(value: object, length: int = 12) -> str:
    return hashlib.sha1(str(value or "").encode("utf-8", errors="ignore")).hexdigest()[:length].upper()


def normalize_text(value: object) -> str:
    if value is None or (not isinstance(value, (list, dict, tuple)) and pd.isna(value)):
        return ""
    text = str(value).lower().replace("’", "'")
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^a-z0-9%$.'\-\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_datetime(value: object) -> pd.Timestamp:
    return pd.to_datetime(value, utc=True, errors="coerce")


def days_between(a: object, b: object) -> float:
    da, db = parse_datetime(a), parse_datetime(b)
    if pd.isna(da) or pd.isna(db):
        return 999.0
    return abs((da - db).total_seconds()) / 86400.0


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        return default if pd.isna(value) else float(value)
    except Exception:
        return default


def read_table(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.read_excel(path)


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


@contextmanager
def exclusive_lock(path: Path, stale_seconds: int = 7200):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        age = time.time() - path.stat().st_mtime
        if age > stale_seconds:
            path.unlink(missing_ok=True)
        else:
            raise RuntimeError(f"Another grouping run is active: {path}")
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"pid": os.getpid(), "started_at": utc_string()}))
        yield
    finally:
        path.unlink(missing_ok=True)


# =============================================================================
# Feature extraction
# =============================================================================

def token_set(text: object) -> Set[str]:
    return {w for w in normalize_text(text).split() if len(w) > 2 and w not in STOP_WORDS}


def title_fingerprint(title: object) -> str:
    words = [w for w in normalize_text(title).split() if len(w) > 2 and w not in STOP_WORDS]
    seen: Set[str] = set()
    ordered: List[str] = []
    for word in words:
        if word not in seen:
            seen.add(word)
            ordered.append(word)
    return " ".join(ordered[:20])


def article_type(text: object) -> str:
    norm = normalize_text(text)
    if any(term in norm for term in MARKET_TERMS):
        return "market_summary"
    if any(term in norm for term in EVENT_PHRASES) or re.search(r"\b(bhd|berhad)\b", norm):
        return "company_event"
    return "general_business"


def market_direction(text: object) -> str:
    tokens = set(normalize_text(text).split())
    up = bool(tokens & UP_TERMS)
    down = bool(tokens & DOWN_TERMS)
    if any(term in normalize_text(text) for term in MIXED_TERMS) or (up and down):
        return "mixed"
    if up:
        return "up"
    if down:
        return "down"
    return "unknown"


def event_signature(text: object) -> str:
    norm = normalize_text(text)
    return ", ".join(sorted({phrase for phrase in EVENT_PHRASES if phrase in norm}))


def entity_signature(title: object, a_type: str) -> str:
    if a_type == "market_summary":
        return "MARKET"
    words = normalize_text(title).split()
    entity: List[str] = []
    for word in words:
        if word in EVENT_TRIGGER_WORDS or word in {"expected", "forecast", "sees", "set", "plans", "eyes"}:
            break
        if word not in STOP_WORDS and len(word) > 1:
            entity.append(word)
        if len(entity) >= 5:
            break
    if not entity:
        entity = [w for w in words if w not in STOP_WORDS][:4]
    return " ".join(entity)


def entity_overlap(a: object, b: object) -> float:
    sa, sb = token_set(a), token_set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(min(len(sa), len(sb)), 1)


def title_similarity(a: object, b: object) -> float:
    aa, bb = normalize_text(a), normalize_text(b)
    return SequenceMatcher(None, aa, bb).ratio() if aa and bb else 0.0


def tfidf_similarity(a: object, b: object) -> float:
    aa, bb = normalize_text(a), normalize_text(b)
    if not aa or not bb:
        return 0.0
    if aa == bb:
        return 1.0
    try:
        matrix = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit_transform([aa, bb])
        return float(cosine_similarity(matrix[0:1], matrix[1:2])[0, 0])
    except Exception:
        return title_similarity(aa, bb)


def shared_keyword_count(a: object, b: object) -> int:
    return len(token_set(a) & token_set(b))


def prepare_articles(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in [
        "run_id", "news_id", "source", "title", "summary", "url", "normalized_url",
        "published_datetime", "clean_text", "title_clean", "title_fingerprint",
        "content_hash", "relevance_label", "collection_status", "quality_flags",
    ]:
        if col not in df.columns:
            df[col] = ""
    if "relevance_score" not in df.columns:
        df["relevance_score"] = 0
    if "pipeline_eligible" not in df.columns:
        df["pipeline_eligible"] = 1
    if "schema_version" not in df.columns:
        df["schema_version"] = "legacy"

    df["title_clean"] = df.apply(lambda r: normalize_text(r["title_clean"] or r["title"]), axis=1)
    df["clean_text"] = df.apply(lambda r: normalize_text(r["clean_text"] or f"{r['title']} {r['summary']}"), axis=1)
    df["title_fingerprint"] = df.apply(lambda r: str(r["title_fingerprint"] or title_fingerprint(r["title"])), axis=1)
    df["content_hash"] = df.apply(lambda r: str(r["content_hash"] or stable_hash(r["clean_text"], 18)), axis=1)
    df["normalized_url"] = df.apply(lambda r: str(r["normalized_url"] or str(r["url"]).split("?")[0]), axis=1)
    df["published_datetime_parsed"] = df["published_datetime"].map(parse_datetime)
    df["article_type"] = df["clean_text"].map(article_type)
    df["market_direction"] = df["clean_text"].map(market_direction)
    df["event_signature"] = df["clean_text"].map(event_signature)
    df["entity_signature"] = df.apply(lambda r: entity_signature(r["title"], r["article_type"]), axis=1)
    df["topic_keywords"] = df["clean_text"].map(lambda x: ", ".join(sorted(token_set(x))[:15]))
    df["text_length"] = df["clean_text"].str.len()
    return df.drop_duplicates(subset=["news_id"], keep="last").reset_index(drop=True)



LEGACY_SOURCE_MINIMUM_ACCEPT_SCORE = {
    "The Star Business": 1,
    "The Edge Malaysia": 1,
    "Bernama Business": 2,
}

LEGACY_HARD_NOISE_TITLES = {
    "bernama",
    "the star",
    "the edge malaysia",
    "malaysian national news agency",
}


def infer_legacy_collection_metadata(row: pd.Series) -> tuple[str, int, str]:
    """
    Infer collection metadata for old v2 records that pre-date collection_status.

    This mirrors the v3 collection policy:
    - hard-invalid records -> REJECTED
    - financially relevant records meeting the source threshold -> ACCEPTED
    - otherwise valid but uncertain records -> REVIEW
    """
    title = str(row.get("title", "") or "").strip()
    url = str(row.get("url", "") or "").strip()
    published = parse_datetime(row.get("published_datetime", ""))
    normalized_title = normalize_text(title)
    flags: List[str] = []

    if not normalized_title:
        flags.append("missing_title")
    if not url:
        flags.append("missing_url")
    if pd.isna(published):
        flags.append("missing_published_datetime")
    if normalized_title in LEGACY_HARD_NOISE_TITLES:
        flags.append("source_landing_page")
    if normalized_title and len(normalized_title.split()) < 3:
        flags.append("title_too_short")

    if flags:
        flags.append("legacy_status_inferred")
        return "REJECTED", 0, ", ".join(dict.fromkeys(flags))

    score = safe_float(row.get("relevance_score", 0), 0.0)
    source = str(row.get("source", "") or "")
    threshold = LEGACY_SOURCE_MINIMUM_ACCEPT_SCORE.get(source, 1)

    existing_flags = str(row.get("quality_flags", "") or "").strip()
    if score >= threshold:
        status, eligible = "ACCEPTED", 1
    else:
        status, eligible = "REVIEW", 0
        flags.append("low_keyword_score_trusted_source")

    if existing_flags and existing_flags.lower() not in {"nan", "none"}:
        flags.insert(0, existing_flags)
    flags.append("legacy_status_inferred")
    return status, eligible, ", ".join(dict.fromkeys(flags))



def enrich_members_from_article_master(
    members: pd.DataFrame,
    article_master: pd.DataFrame,
) -> pd.DataFrame:
    """
    Backfill article metadata in historical group members by matching news_id.

    This is mainly for records created by older grouping versions that did not
    preserve fields such as collection_status, pipeline_eligible or quality_flags.
    Existing non-empty group-member values are kept.
    """
    if members.empty or article_master.empty or "news_id" not in members.columns:
        return members

    enriched = members.copy()
    master = prepare_articles(article_master).drop_duplicates("news_id", keep="last")

    backfill_columns = [
        "run_id", "schema_version", "source", "source_type", "title", "summary",
        "url", "normalized_url", "published_datetime", "clean_text", "title_clean",
        "title_fingerprint", "content_hash", "relevance_score", "relevance_label",
        "collection_status", "pipeline_eligible", "quality_flags",
        "article_type", "market_direction", "event_signature", "entity_signature",
        "topic_keywords", "text_length",
    ]
    available = [col for col in backfill_columns if col in master.columns]
    if not available:
        return enriched

    lookup = master.set_index(master["news_id"].astype(str))[available]

    for col in available:
        if col not in enriched.columns:
            enriched[col] = pd.NA

        current = enriched[col]
        missing = current.isna() | current.astype(str).str.strip().str.lower().isin(
            {"", "nan", "nat", "none"}
        )
        mapped = enriched["news_id"].astype(str).map(lookup[col])
        enriched.loc[missing, col] = mapped.loc[missing]

    # Some legacy article-master rows also pre-date collection_status. When the
    # master lookup cannot supply it, infer the status using the same v3 policy.
    status_missing = (
        enriched["collection_status"].isna()
        | enriched["collection_status"].astype(str).str.strip().str.lower().isin(
            {"", "nan", "nat", "none"}
        )
    )

    for idx in enriched.index[status_missing]:
        status, eligible, flags = infer_legacy_collection_metadata(enriched.loc[idx])
        enriched.at[idx, "collection_status"] = status
        enriched.at[idx, "pipeline_eligible"] = eligible
        enriched.at[idx, "quality_flags"] = flags

    return enriched


# =============================================================================
# Schema migration and persistence
# =============================================================================

def existing_schema_version(config: GroupingConfig) -> Optional[str]:
    if not config.schema_path.exists():
        return None
    try:
        return str(json.loads(config.schema_path.read_text(encoding="utf-8")).get("schema_version"))
    except Exception:
        return None


def backup_old_grouping_files(config: GroupingConfig) -> Optional[Path]:
    candidates = [config.master_path(k) for k in ("summary", "members", "relations", "updates")]
    candidates += [config.root() / name for name in OUTPUT_FILENAMES.values()]
    existing = [p for p in candidates if p.exists()]
    if not existing:
        return None
    backup_dir = config.archive_dir / f"grouping_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for path in existing:
        shutil.copy2(path, backup_dir / path.name)
    return backup_dir


def load_master_tables(config: GroupingConfig) -> Dict[str, pd.DataFrame]:
    return {name: read_table(config.master_path(name)) for name in ("summary", "members", "relations", "updates")}


def write_schema_marker(config: GroupingConfig) -> None:
    config.schema_path.parent.mkdir(parents=True, exist_ok=True)
    config.schema_path.write_text(json.dumps({
        "schema_version": SCHEMA_VERSION,
        "updated_at": utc_string(),
        "description": "Incremental news grouping schema v3",
    }, indent=2), encoding="utf-8")


def sqlite_safe_df(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for col in result.columns:
        if pd.api.types.is_datetime64_any_dtype(result[col]):
            result[col] = result[col].map(lambda x: None if pd.isna(x) else pd.Timestamp(x).isoformat())
        elif result[col].dtype == "object":
            result[col] = result[col].map(lambda x: _sqlite_safe_value(x))
    return result.replace({np.nan: None, pd.NaT: None})


def _sqlite_safe_value(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple, set, dict)):
        return json.dumps(value, ensure_ascii=False, default=str)
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, (str, int, float, bytes)):
        return value
    return str(value)


def save_database(config: GroupingConfig, outputs: Dict[str, pd.DataFrame], master: Dict[str, pd.DataFrame], meta: dict) -> None:
    if not config.save_database:
        return
    config.database_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(config.db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        tables = {
            "similarity_results": outputs["similarity_results"],
            "grouped_news": outputs["grouped_news"],
            "primary_news": outputs["primary_news"],
            "news_group_summary": outputs["news_group_summary"],
            "news_group_updates": outputs["news_group_updates"],
            "unprocessed_news_review": outputs["unprocessed_news_review"],
            "group_members_master": master["members"],
            "news_groups_master": master["summary"],
            "article_relations_master": master["relations"],
            "news_group_updates_master": master["updates"],
        }
        for name, df in tables.items():
            sqlite_safe_df(df).to_sql(name, conn, if_exists="replace", index=False)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS grouping_runs (
                grouping_run_id TEXT PRIMARY KEY, source_collection_run_id TEXT,
                schema_version TEXT, mode TEXT, started_at TEXT, completed_at TEXT,
                input_records INTEGER, processed_records INTEGER, skipped_existing INTEGER,
                new_groups INTEGER, same_story_added INTEGER, updates_added INTEGER,
                duplicates_added INTEGER, total_groups INTEGER, total_members INTEGER,
                validation_json TEXT
            )
        """)
        conn.execute("""
            INSERT OR REPLACE INTO grouping_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            meta["grouping_run_id"], meta["source_collection_run_id"], SCHEMA_VERSION,
            meta["mode"], meta["started_at"], meta["completed_at"], meta["input_records"],
            meta["processed_records"], meta["skipped_existing_articles"], meta["new_story_groups_created"],
            meta["same_story_articles_added"], meta["update_articles_added"], meta["duplicate_articles_found"],
            meta["total_groups_in_master"], meta["total_grouped_articles_in_master"],
            json.dumps(meta["validation"], ensure_ascii=False),
        ))


# =============================================================================
# Grouping logic
# =============================================================================

def compute_primary_score(row: pd.Series, newest: Optional[pd.Timestamp]) -> float:
    relevance = min(max(safe_float(row.get("relevance_score", 0)), 0), 15) / 15
    source = SOURCE_PRIORITY.get(str(row.get("source", "")), 1.0) / 3
    text = min(len(str(row.get("clean_text", ""))) / 500, 1)
    url = 1.0 if str(row.get("url", "")).startswith("http") else 0.0
    recency = 0.5
    dt = parse_datetime(row.get("published_datetime", ""))
    if newest is not None and pd.notna(newest) and pd.notna(dt):
        recency = max(0.0, 1 - min(max((newest - dt).total_seconds() / 86400, 0) / 21, 1))
    accepted = 1.0 if str(row.get("collection_status", "ACCEPTED")) == "ACCEPTED" else 0.6
    return round(0.30 * relevance + 0.22 * source + 0.18 * text + 0.10 * url + 0.10 * recency + 0.10 * accepted, 4)


def relation_to_group(row: pd.Series, candidate: pd.Series, config: GroupingConfig) -> Dict[str, object]:
    t_sim = title_similarity(row.get("title_clean", row.get("title", "")), candidate.get("primary_title_clean", candidate.get("primary_title", "")))
    x_sim = tfidf_similarity(row.get("clean_text", ""), candidate.get("group_text", candidate.get("primary_clean_text", "")))
    e_overlap = entity_overlap(row.get("entity_signature", ""), candidate.get("entity_signature", ""))
    shared = shared_keyword_count(row.get("clean_text", ""), candidate.get("group_text", ""))
    event_overlap = shared_keyword_count(row.get("event_signature", ""), candidate.get("event_signature", ""))
    days = days_between(row.get("published_datetime", ""), candidate.get("last_updated_at", candidate.get("primary_published_datetime", "")))
    overall = round(0.42 * t_sim + 0.43 * x_sim + 0.15 * e_overlap, 4)

    new_hash, old_hash = str(row.get("content_hash", "")), str(candidate.get("primary_content_hash", ""))
    new_url, old_url = str(row.get("normalized_url", "")), str(candidate.get("primary_normalized_url", ""))
    new_fp, old_fp = str(row.get("title_fingerprint", "")), str(candidate.get("primary_title_fingerprint", ""))
    new_type, old_type = str(row.get("article_type", "")), str(candidate.get("group_type", ""))
    new_dir, old_dir = str(row.get("market_direction", "unknown")), str(candidate.get("market_direction", "unknown"))

    relation, decision, reason = "New Story", False, "No grouping rule passed."
    if new_hash and old_hash and new_hash == old_hash:
        relation, decision, reason = "Exact Duplicate", True, "Same content hash."
    elif new_url and old_url and new_url == old_url:
        relation, decision, reason = "Exact Duplicate", True, "Same normalized URL."
    elif new_fp and old_fp and new_fp == old_fp:
        relation, decision, reason = "Exact Duplicate", True, "Same title fingerprint."
    elif t_sim >= 0.92 and x_sim >= 0.68 and days <= 7:
        relation, decision, reason = "Exact Duplicate", True, "Near-identical title and content."
    elif new_type == "market_summary" or old_type == "market_summary":
        direction_ok = new_dir == old_dir or "unknown" in {new_dir, old_dir} or "mixed" in {new_dir, old_dir}
        if days <= config.candidate_days_market and direction_ok and (overall >= 0.62 or (t_sim >= 0.68 and shared >= 2)):
            relation, decision, reason = "Same Story", True, "Same short market session and compatible direction."
    elif new_type == "company_event" and old_type == "company_event":
        if e_overlap >= 0.60 and days <= 5 and (
            overall >= 0.58 or t_sim >= 0.72 or
            (days <= 3 and event_overlap >= 1 and shared >= 3 and overall >= 0.38)
        ):
            relation, decision, reason = "Same Story", True, "Same company and same recent event coverage."
        elif e_overlap >= 0.60 and days <= config.candidate_days_company and ((event_overlap >= 1 and overall >= 0.30) or (shared >= 3 and overall >= 0.38)):
            relation, decision, reason = "Update News", True, "Same company with a related later development inside the update window."
    else:
        if days <= config.candidate_days_general and overall >= 0.72 and shared >= 2:
            relation, decision, reason = "Same Story", True, "High general-story similarity."
        elif days <= config.candidate_days_general and overall >= 0.58 and shared >= 4:
            relation, decision, reason = "Update News", True, "Related topic with sufficient shared evidence."

    return {
        "title_similarity": round(t_sim, 4), "text_similarity": round(x_sim, 4),
        "entity_overlap": round(e_overlap, 4), "overall_similarity": overall,
        "date_diff_days": round(float(days), 2), "shared_keyword_count": int(shared),
        "event_overlap_count": int(event_overlap), "relation_type": relation,
        "group_decision": bool(decision), "decision_reason": reason,
    }


def create_group(row: pd.Series, grouping_run_id: str, run_time: str) -> Tuple[dict, dict, dict]:
    group_id = f"GROUP_{stable_hash(row.get('news_id', ''), 12)}"
    label = str(row.get("title", "Untitled"))[:110]
    score = compute_primary_score(row, parse_datetime(row.get("published_datetime", "")))
    member = row.to_dict()
    member.update({
        "group_id": group_id, "group_label": label, "article_role": "Primary Article",
        "primary_news_id": row.get("news_id", ""), "relation_to_primary": "New Story",
        "similarity_to_primary": 1.0, "added_grouping_run_id": grouping_run_id,
        "added_at": run_time, "primary_selection_score": score,
        "primary_selection_reason": "First article created the group.",
    })
    summary = {
        "schema_version": SCHEMA_VERSION, "group_id": group_id, "group_label": label,
        "primary_news_id": row.get("news_id", ""), "primary_title": row.get("title", ""),
        "primary_source": row.get("source", ""), "primary_published_datetime": row.get("published_datetime", ""),
        "primary_clean_text": row.get("clean_text", ""), "primary_title_clean": row.get("title_clean", ""),
        "primary_title_fingerprint": row.get("title_fingerprint", ""), "primary_content_hash": row.get("content_hash", ""),
        "primary_normalized_url": row.get("normalized_url", ""), "group_type": row.get("article_type", "general_business"),
        "entity_signature": row.get("entity_signature", ""), "event_signature": row.get("event_signature", ""),
        "market_direction": row.get("market_direction", "unknown"), "group_status": "New Story",
        "created_at": run_time, "last_updated_at": row.get("published_datetime", run_time),
        "group_size": 1, "related_count": 0, "sources_in_group": row.get("source", ""),
        "date_range": str(row.get("published_datetime", "")), "relation_types": "New Story",
        "max_similarity": 1.0, "avg_similarity": 1.0, "group_text": row.get("clean_text", ""),
        "primary_selection_score": score,
        "primary_selection_reason": "First article created the group.",
        "created_grouping_run_id": grouping_run_id, "last_grouping_run_id": grouping_run_id,
    }
    update = {
        "grouping_run_id": grouping_run_id, "source_collection_run_id": row.get("run_id", ""),
        "group_id": group_id, "group_label": label, "update_type": "New Story",
        "article_news_id": row.get("news_id", ""), "article_title": row.get("title", ""),
        "relation_type": "New Story", "similarity": 1.0, "recorded_at": run_time,
    }
    return summary, member, update


def candidate_groups(row: pd.Series, summary: pd.DataFrame, config: GroupingConfig) -> pd.DataFrame:
    if summary.empty:
        return summary
    c = summary.copy()
    a_type = str(row.get("article_type", "general_business"))
    limit = config.candidate_days_market if a_type == "market_summary" else config.candidate_days_company if a_type == "company_event" else config.candidate_days_general
    c["_days"] = c["last_updated_at"].map(lambda value: days_between(row.get("published_datetime", ""), value))
    c = c[c["_days"] <= limit].copy()
    if c.empty:
        return c
    c["_entity_overlap"] = c["entity_signature"].fillna("").map(lambda value: entity_overlap(row.get("entity_signature", ""), value))
    c["_shared"] = c["group_text"].fillna("").map(lambda value: shared_keyword_count(row.get("clean_text", ""), value))
    if a_type == "company_event":
        entity_candidates = c[c["_entity_overlap"] >= 0.34]
        if not entity_candidates.empty:
            c = entity_candidates
    elif a_type == "market_summary":
        c = c[c["group_type"].eq("market_summary")]
    return c.sort_values(["_entity_overlap", "_shared", "_days"], ascending=[False, False, True]).head(config.max_candidate_groups)


def relation_row(row: pd.Series, candidate: pd.Series, relation: dict, grouping_run_id: str) -> dict:
    return {
        "grouping_run_id": grouping_run_id,
        "source_collection_run_id": row.get("run_id", ""),
        "pair_id": f"PAIR_{stable_hash(str(row.get('news_id','')) + '|' + str(candidate.get('primary_news_id','')), 14)}",
        "news_id_1": row.get("news_id", ""), "news_id_2": candidate.get("primary_news_id", ""),
        "group_id": candidate.get("group_id", ""), "title_1": row.get("title", ""),
        "title_2": candidate.get("primary_title", ""), "source_1": row.get("source", ""),
        "source_2": candidate.get("primary_source", ""), **relation,
    }


def append_member(row: pd.Series, group: pd.Series, relation: dict, grouping_run_id: str, run_time: str) -> dict:
    member = row.to_dict()
    member.update({
        "group_id": group.get("group_id", ""), "group_label": group.get("group_label", ""),
        "article_role": "Related Article", "primary_news_id": group.get("primary_news_id", ""),
        "relation_to_primary": relation["relation_type"], "similarity_to_primary": relation["overall_similarity"],
        "added_grouping_run_id": grouping_run_id, "added_at": run_time,
        "primary_selection_score": np.nan, "primary_selection_reason": "",
    })
    return member


def refresh_group(group_id: str, members: pd.DataFrame, old: Optional[pd.Series], grouping_run_id: str, run_time: str) -> dict:
    g = members[members["group_id"].astype(str).eq(str(group_id))].copy()
    if g.empty:
        return {}
    newest = g["published_datetime"].map(parse_datetime).max()
    g["_score"] = g.apply(lambda r: compute_primary_score(r, newest), axis=1)
    g["_dt"] = g["published_datetime"].map(parse_datetime)
    primary = g.sort_values(["_score", "_dt"], ascending=[False, False]).iloc[0]
    primary_id = primary.get("news_id", "")
    label = str(primary.get("title", "Untitled"))[:110]

    mask = members["group_id"].astype(str).eq(str(group_id))
    members.loc[mask, "primary_news_id"] = primary_id
    members.loc[mask, "group_label"] = label
    members.loc[mask, "article_role"] = "Related Article"
    pmask = mask & members["news_id"].astype(str).eq(str(primary_id))
    members.loc[pmask, "article_role"] = "Primary Article"
    members.loc[pmask, "relation_to_primary"] = "New Story"
    members.loc[pmask, "similarity_to_primary"] = 1.0

    # Keep member evidence consistent when a better primary article replaces the old primary.
    primary_candidate = pd.Series({
        "primary_title_clean": primary.get("title_clean", ""),
        "primary_title": primary.get("title", ""),
        "group_text": primary.get("clean_text", ""),
        "primary_clean_text": primary.get("clean_text", ""),
        "entity_signature": primary.get("entity_signature", ""),
        "event_signature": primary.get("event_signature", ""),
        "market_direction": primary.get("market_direction", "unknown"),
        "primary_content_hash": primary.get("content_hash", ""),
        "primary_normalized_url": primary.get("normalized_url", ""),
        "primary_title_fingerprint": primary.get("title_fingerprint", ""),
        "group_type": primary.get("article_type", ""),
        "last_updated_at": primary.get("published_datetime", ""),
    })
    for idx, related_row in members[mask & ~pmask].iterrows():
        rel = relation_to_group(related_row, primary_candidate, GroupingConfig())
        members.at[idx, "similarity_to_primary"] = rel["overall_similarity"]
        if str(members.at[idx, "relation_to_primary"]) in {"", "New Story", "nan"}:
            members.at[idx, "relation_to_primary"] = rel["relation_type"] if rel["group_decision"] else "Related Coverage"

    current = members[mask].copy()
    sources = sorted(set(current["source"].dropna().astype(str)))
    relation_types = sorted(set(current["relation_to_primary"].dropna().astype(str)))
    dates = current["published_datetime"].map(parse_datetime).dropna()
    similarities = pd.to_numeric(current["similarity_to_primary"], errors="coerce").fillna(0)
    if "Update News" in relation_types:
        status = "Updated Story"
    elif "Exact Duplicate" in relation_types:
        status = "Duplicate Group"
    elif len(current) > 1:
        status = "Same Story Group"
    else:
        status = "New Story"

    return {
        "schema_version": SCHEMA_VERSION, "group_id": group_id, "group_label": label,
        "primary_news_id": primary_id, "primary_title": primary.get("title", ""),
        "primary_source": primary.get("source", ""), "primary_published_datetime": primary.get("published_datetime", ""),
        "primary_clean_text": primary.get("clean_text", ""), "primary_title_clean": primary.get("title_clean", ""),
        "primary_title_fingerprint": primary.get("title_fingerprint", ""), "primary_content_hash": primary.get("content_hash", ""),
        "primary_normalized_url": primary.get("normalized_url", ""), "group_type": primary.get("article_type", "general_business"),
        "entity_signature": primary.get("entity_signature", ""), "event_signature": primary.get("event_signature", ""),
        "market_direction": primary.get("market_direction", "unknown"), "group_status": status,
        "created_at": old.get("created_at", run_time) if old is not None else run_time,
        "last_updated_at": str(dates.max()) if not dates.empty else run_time,
        "group_size": int(len(current)), "related_count": int(max(len(current) - 1, 0)),
        "sources_in_group": ", ".join(sources),
        "date_range": "" if dates.empty else (str(dates.min().date()) if dates.min().date() == dates.max().date() else f"{dates.min().date()} to {dates.max().date()}"),
        "relation_types": ", ".join(relation_types), "max_similarity": round(float(similarities.max()), 4),
        "avg_similarity": round(float(similarities.mean()), 4),
        "group_text": normalize_text(" ".join(current["clean_text"].fillna("").astype(str)))[:3000],
        "primary_selection_score": round(float(primary["_score"]), 4),
        "primary_selection_reason": "Selected by relevance, source quality, text completeness, URL, recency, and collection status.",
        "created_grouping_run_id": old.get("created_grouping_run_id", grouping_run_id) if old is not None else grouping_run_id,
        "last_grouping_run_id": grouping_run_id,
    }


def validate_outputs(summary: pd.DataFrame, members: pd.DataFrame) -> dict:
    errors: List[str] = []
    if members.empty:
        errors.append("No grouped articles were produced.")
    if not members.empty and members["news_id"].astype(str).duplicated().any():
        errors.append("Duplicate news_id assignments exist in group members.")
    if not members.empty:
        primary_counts = members[members["article_role"].eq("Primary Article")].groupby("group_id").size()
        bad = primary_counts[primary_counts.ne(1)]
        if len(bad):
            errors.append(f"Groups without exactly one primary: {bad.index.tolist()[:10]}")
        missing_primary_groups = set(members["group_id"].astype(str)) - set(primary_counts.index.astype(str))
        if missing_primary_groups:
            errors.append(f"Groups missing primary article: {list(missing_primary_groups)[:10]}")
    if not summary.empty and not members.empty:
        actual = members.groupby("group_id").size().to_dict()
        mismatches = [str(r["group_id"]) for _, r in summary.iterrows() if int(r.get("group_size", 0)) != int(actual.get(r["group_id"], 0))]
        if mismatches:
            errors.append(f"Group-size mismatch: {mismatches[:10]}")
    return {"passed": not errors, "errors": errors}


# =============================================================================
# Main pipeline
# =============================================================================

def run_news_grouping(config: Optional[GroupingConfig] = None) -> Dict[str, object]:
    config = config or GroupingConfig()
    for directory in (config.latest_dir, config.archive_dir, config.master_dir, config.database_dir):
        directory.mkdir(parents=True, exist_ok=True)

    grouping_run_id = f"GROUPRUN_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_time = utc_string()
    schema_changed = existing_schema_version(config) != SCHEMA_VERSION
    rebuild = config.force_rebuild or (config.auto_rebuild_on_schema_change and schema_changed)

    with exclusive_lock(config.lock_path, config.lock_timeout_seconds):
        backup_dir = backup_old_grouping_files(config) if rebuild else None
        input_path = Path(config.input_path) if config.input_path else (config.article_master_path if rebuild and config.article_master_path.exists() else config.latest_collection_path)
        if not input_path.exists():
            fallback = config.root() / "collected_news.csv"
            if fallback.exists():
                input_path = fallback
            else:
                raise FileNotFoundError("No collected news input found. Run 01 v3 first.")

        input_df = prepare_articles(read_table(input_path))
        if input_df.empty:
            raise ValueError("Collected news input is empty.")

        review_mask = input_df["collection_status"].astype(str).eq("REVIEW")
        review_df = input_df[review_mask].copy()
        rejected_mask = input_df["collection_status"].astype(str).eq("REJECTED")
        process_df = input_df[~rejected_mask].copy()
        if not config.include_review_articles:
            process_df = process_df[~review_mask].copy()

        if rebuild:
            summary = pd.DataFrame()
            members = pd.DataFrame()
            relations_master = pd.DataFrame()
            updates_master = pd.DataFrame()
            mode = "rebuild_from_article_history"
        else:
            masters = load_master_tables(config)
            summary, members = masters["summary"].copy(), masters["members"].copy()
            relations_master, updates_master = masters["relations"].copy(), masters["updates"].copy()
            mode = "incremental"

        # Enrich historical v2/v3 group members with the latest article-master metadata.
        # This backfills fields such as collection_status without changing group IDs.
        if config.article_master_path.exists() and not members.empty:
            article_master_for_backfill = read_table(config.article_master_path)
            members = enrich_members_from_article_master(members, article_master_for_backfill)

        existing_ids = set(members["news_id"].astype(str)) if not members.empty and "news_id" in members.columns else set()
        new_articles = process_df[~process_df["news_id"].astype(str).isin(existing_ids)].copy()
        new_articles = new_articles.sort_values("published_datetime_parsed", ascending=True).reset_index(drop=True)
        source_collection_run_id = str(input_df["run_id"].dropna().iloc[-1]) if input_df["run_id"].notna().any() else "RUN_UNKNOWN"

        relation_rows: List[dict] = []
        update_rows: List[dict] = []
        changed_groups: Set[str] = set()
        counts = {"new": 0, "same": 0, "update": 0, "duplicate": 0}

        for _, row in new_articles.iterrows():
            candidates = candidate_groups(row, summary, config)
            accepted_candidates: List[Tuple[pd.Series, dict]] = []
            for _, candidate in candidates.iterrows():
                relation = relation_to_group(row, candidate, config)
                relation_rows.append(relation_row(row, candidate, relation, grouping_run_id))
                if relation["group_decision"]:
                    accepted_candidates.append((candidate, relation))

            if accepted_candidates:
                priority = {"Exact Duplicate": 3, "Same Story": 2, "Update News": 1}
                candidate, relation = max(
                    accepted_candidates,
                    key=lambda pair: (priority.get(pair[1]["relation_type"], 0), pair[1]["overall_similarity"], -pair[1]["date_diff_days"]),
                )
                member = append_member(row, candidate, relation, grouping_run_id, run_time)
                members = pd.concat([members, pd.DataFrame([member])], ignore_index=True)
                gid = str(candidate["group_id"])
                changed_groups.add(gid)
                key = "duplicate" if relation["relation_type"] == "Exact Duplicate" else "same" if relation["relation_type"] == "Same Story" else "update"
                counts[key] += 1
                update_rows.append({
                    "grouping_run_id": grouping_run_id, "source_collection_run_id": row.get("run_id", ""),
                    "group_id": gid, "group_label": candidate.get("group_label", ""),
                    "update_type": "Duplicate Found" if key == "duplicate" else "Same Story Added" if key == "same" else "Existing Story Updated",
                    "article_news_id": row.get("news_id", ""), "article_title": row.get("title", ""),
                    "relation_type": relation["relation_type"], "similarity": relation["overall_similarity"],
                    "recorded_at": run_time,
                })
            else:
                new_summary, member, update = create_group(row, grouping_run_id, run_time)
                summary = pd.concat([summary, pd.DataFrame([new_summary])], ignore_index=True)
                members = pd.concat([members, pd.DataFrame([member])], ignore_index=True)
                changed_groups.add(new_summary["group_id"])
                update_rows.append(update)
                counts["new"] += 1

        if not members.empty:
            members = members.drop_duplicates(subset=["news_id"], keep="last").reset_index(drop=True)

        if changed_groups:
            unchanged = summary[~summary["group_id"].astype(str).isin(changed_groups)].copy() if not summary.empty else pd.DataFrame()
            rebuilt_rows = []
            for gid in sorted(changed_groups):
                old = None
                if not summary.empty and "group_id" in summary.columns:
                    matches = summary[summary["group_id"].astype(str).eq(str(gid))]
                    old = matches.iloc[-1] if not matches.empty else None
                refreshed = refresh_group(gid, members, old, grouping_run_id, run_time)
                if refreshed:
                    rebuilt_rows.append(refreshed)
            summary = pd.concat([unchanged, pd.DataFrame(rebuilt_rows)], ignore_index=True)

        if not summary.empty:
            summary = summary.drop_duplicates(subset=["group_id"], keep="last").sort_values(["last_updated_at", "group_size"], ascending=[False, False]).reset_index(drop=True)

        relation_df = pd.DataFrame(relation_rows)
        if relation_df.empty:
            relation_df = pd.DataFrame(columns=[
                "grouping_run_id", "source_collection_run_id", "pair_id", "news_id_1", "news_id_2",
                "group_id", "title_1", "title_2", "source_1", "source_2", "title_similarity",
                "text_similarity", "entity_overlap", "overall_similarity", "date_diff_days",
                "shared_keyword_count", "event_overlap_count", "relation_type", "group_decision",
                "decision_reason",
            ])
        updates_df = pd.DataFrame(update_rows)
        if updates_df.empty:
            updates_df = pd.DataFrame(columns=[
                "grouping_run_id", "source_collection_run_id", "group_id", "group_label",
                "update_type", "article_news_id", "article_title", "relation_type",
                "similarity", "recorded_at",
            ])
        if relations_master.empty:
            relations_all = relation_df.copy()
        elif relation_df.empty:
            relations_all = relations_master.copy()
        else:
            relations_all = pd.concat([relations_master, relation_df], ignore_index=True)
        if not relations_all.empty and "pair_id" in relations_all.columns:
            relations_all = relations_all.drop_duplicates(subset=["pair_id", "grouping_run_id"], keep="last")
        if updates_master.empty:
            updates_all = updates_df.copy()
        elif updates_df.empty:
            updates_all = updates_master.copy()
        else:
            updates_all = pd.concat([updates_master, updates_df], ignore_index=True)

        primary_news = members[members["article_role"].eq("Primary Article")].copy() if not members.empty else pd.DataFrame()
        if not primary_news.empty and not summary.empty:
            add_cols = ["group_id", "group_size", "related_count", "sources_in_group", "date_range", "relation_types", "group_status", "entity_signature", "event_signature"]
            primary_news = primary_news.drop(columns=[c for c in add_cols if c in primary_news.columns and c != "group_id"], errors="ignore")
            primary_news = primary_news.merge(summary[add_cols], on="group_id", how="left")
            related_rows = []
            for gid, group in members.groupby("group_id"):
                related = group[~group["article_role"].eq("Primary Article")]
                related_rows.append({
                    "group_id": gid,
                    "related_news_ids": "; ".join(related["news_id"].astype(str)),
                    "related_titles": " | ".join(related["title"].astype(str).head(8)),
                    "related_sources": ", ".join(sorted(set(related["source"].astype(str)))),
                })
            primary_news = primary_news.merge(pd.DataFrame(related_rows), on="group_id", how="left")

        if primary_news.empty:
            primary_news = pd.DataFrame(columns=[
                "news_id", "group_id", "group_label", "title", "summary", "clean_text", "source",
                "url", "published_datetime", "relevance_score", "relevance_label", "group_size",
                "related_count", "related_news_ids", "related_titles", "related_sources",
            ])

        validation = validate_outputs(summary, members)
        if not validation["passed"]:
            raise RuntimeError("Grouping validation failed: " + " | ".join(validation["errors"]))

        outputs = {
            "similarity_results": relation_df,
            "grouped_news": members,
            "primary_news": primary_news,
            "news_group_summary": summary,
            "news_group_updates": updates_df,
            "unprocessed_news_review": review_df if not config.include_review_articles else pd.DataFrame(columns=review_df.columns),
        }

        meta = {
            "schema_version": SCHEMA_VERSION,
            "grouping_run_id": grouping_run_id,
            "source_collection_run_id": source_collection_run_id,
            "mode": mode,
            "started_at": run_time,
            "completed_at": utc_string(),
            "input_path": str(input_path),
            "input_records": int(len(input_df)),
            "processed_records": int(len(new_articles)),
            "skipped_existing_articles": int(len(process_df) - len(new_articles)),
            "review_articles_included": bool(config.include_review_articles),
            "review_articles_seen": int(len(review_df)),
            "new_story_groups_created": counts["new"],
            "same_story_articles_added": counts["same"],
            "update_articles_added": counts["update"],
            "duplicate_articles_found": counts["duplicate"],
            "total_groups_in_master": int(len(summary)),
            "total_grouped_articles_in_master": int(len(members)),
            "validation": validation,
            "backup_directory": str(backup_dir) if backup_dir else "",
            "output_files": OUTPUT_FILENAMES,
        }

        # Database is written before replacing CSV master snapshots. If SQL validation fails,
        # the existing CSV masters remain intact.
        master_tables = {"summary": summary, "members": members, "relations": relations_all, "updates": updates_all}
        save_database(config, outputs, master_tables, meta)

        for key, filename in OUTPUT_FILENAMES.items():
            atomic_write_csv(outputs[key], config.root() / filename)
            atomic_write_csv(outputs[key], config.latest_dir / filename)
            atomic_write_csv(outputs[key], config.archive_dir / f"{grouping_run_id}_{filename}")
        atomic_write_csv(summary, config.master_path("summary"))
        atomic_write_csv(members, config.master_path("members"))
        atomic_write_csv(relations_all, config.master_path("relations"))
        atomic_write_csv(updates_all, config.master_path("updates"))
        write_schema_marker(config)
        (config.latest_dir / "news_grouping_run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 72)
    print("02 News Grouping v3 completed")
    print("=" * 72)
    print(f"Mode: {meta['mode']} | Input: {meta['input_records']} | Processed: {meta['processed_records']}")
    print(f"New groups: {meta['new_story_groups_created']} | Same story: {meta['same_story_articles_added']} | Updates: {meta['update_articles_added']} | Duplicates: {meta['duplicate_articles_found']}")
    print(f"Master groups: {meta['total_groups_in_master']} | Master members: {meta['total_grouped_articles_in_master']}")
    print(f"Validation passed: {meta['validation']['passed']}")
    print("=" * 72)
    return {"meta": meta, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run News Grouping Pipeline v3")
    parser.add_argument("--rebuild", action="store_true", help="Force a clean rebuild from collected-news history")
    parser.add_argument("--exclude-review", action="store_true", help="Do not group REVIEW articles")
    args = parser.parse_args()
    run_news_grouping(GroupingConfig(force_rebuild=args.rebuild, include_review_articles=not args.exclude_review))
