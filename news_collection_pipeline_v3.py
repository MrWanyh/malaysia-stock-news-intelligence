"""
News Collection Pipeline v3
===========================
Reliable ingestion foundation for a Bursa / Malaysia financial-news monitoring system.

Key design decisions
--------------------
1. No useful article is silently lost because a keyword score is low.
2. Hard noise is rejected; uncertain records are retained as REVIEW records.
3. Latest snapshots, historical master data, run archives, and SQLite history are all updated.
4. Stable identifiers allow scheduled and manual runs to overlap without duplicating articles.
5. The same function is used by Jupyter, Windows Task Scheduler, and the Streamlit button later.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import parse_qsl, quote, urlencode, urlparse, urlunparse

import pandas as pd

try:
    import feedparser
except ImportError as exc:  # pragma: no cover
    raise ImportError("Missing dependency: feedparser. Install it with: pip install feedparser") from exc

SCHEMA_VERSION = "3.0"


# =============================================================================
# Configuration
# =============================================================================

@dataclass(frozen=True)
class NewsSource:
    source: str
    source_type: str
    queries: Tuple[str, ...]
    trusted_business_source: bool = False
    minimum_accept_score: int = 1
    language: str = "en"
    market: str = "MY"
    enabled: bool = True


DEFAULT_NEWS_SOURCES: Tuple[NewsSource, ...] = (
    NewsSource(
        source="Bernama Business",
        source_type="Google News RSS",
        queries=(
            'site:bernama.com/en/business (Bursa OR "FBM KLCI" OR KLCI OR "stock market" OR "Main Market" OR "ACE Market" OR IPO OR shares)',
            'site:bernama.com/en/business ("net profit" OR earnings OR "quarterly results" OR dividend OR acquisition OR contract) Malaysia',
        ),
        trusted_business_source=False,
        minimum_accept_score=2,
    ),
    NewsSource(
        source="The Star Business",
        source_type="Google News RSS",
        queries=(
            'site:thestar.com.my/business (Bursa OR "FBM KLCI" OR KLCI OR "stock market" OR shares OR IPO)',
            'site:thestar.com.my/business ("net profit" OR earnings OR revenue OR dividend OR contract OR acquisition OR disposal OR analyst) Malaysia',
        ),
        trusted_business_source=True,
        minimum_accept_score=1,
    ),
    NewsSource(
        source="The Edge Malaysia",
        source_type="Google News RSS",
        queries=(
            'site:theedgemalaysia.com (Bursa OR "FBM KLCI" OR KLCI OR shares OR IPO OR "Main Market" OR "ACE Market")',
            'site:theedgemalaysia.com ("net profit" OR earnings OR revenue OR analyst OR "target price" OR shareholder OR stake OR acquisition OR disposal OR contract OR PN17 OR GN3)',
        ),
        trusted_business_source=True,
        minimum_accept_score=1,
    ),
)


@dataclass
class CollectionConfig:
    project_root: Path | str = Path(".")
    trigger_type: str = "manual"
    lookback_days: int = 7
    max_articles_per_query: int = 50
    sources: Sequence[NewsSource] = field(default_factory=lambda: DEFAULT_NEWS_SOURCES)
    save_database: bool = True
    update_master: bool = True
    keep_review_records_in_latest: bool = True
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
    def root_latest_csv(self) -> Path:
        return self.root() / "collected_news.csv"

    @property
    def latest_csv(self) -> Path:
        return self.latest_dir / "collected_news.csv"

    @property
    def latest_raw_csv(self) -> Path:
        return self.latest_dir / "collected_news_raw.csv"

    @property
    def latest_review_csv(self) -> Path:
        return self.latest_dir / "collected_news_review.csv"

    @property
    def master_csv(self) -> Path:
        return self.master_dir / "collected_news_master.csv"

    @property
    def db_path(self) -> Path:
        return self.database_dir / "stock_intelligence.db"

    @property
    def lock_path(self) -> Path:
        return self.data_dir / ".news_collection.lock"


OUTPUT_COLUMNS = [
    "schema_version", "run_id", "news_id", "source", "source_type", "query_id",
    "source_query", "rss_url", "feed_entry_id", "publisher_domain",
    "title", "summary", "title_clean", "summary_clean", "clean_text",
    "summary_quality", "relevance_score", "relevance_label", "relevance_hits",
    "collection_status", "pipeline_eligible", "quality_flags",
    "published_datetime", "published_date", "collected_at",
    "url", "google_news_url", "canonical_url", "normalized_url",
    "title_fingerprint", "content_hash", "identity_key",
    "language", "market", "fetch_status",
]

RELEVANCE_GROUPS: Tuple[Tuple[str, Dict[str, int]], ...] = (
    ("market", {
        "bursa malaysia": 4, "fbm klci": 4, "klci": 3, "bursa": 3,
        "stock market": 3, "equity market": 3, "local bourse": 3,
    }),
    ("listing", {
        "initial public offering": 4, "market debut": 4, "ace market": 4,
        "main market": 4, "ipo": 4, "delisting": 3, "listed": 2,
        "listing": 2, "suspended": 2, "trading resume": 3, "pn17": 4, "gn3": 4,
    }),
    ("financial", {
        "quarterly results": 4, "financial results": 3, "net profit": 4,
        "earnings": 3, "revenue": 2, "dividend": 3, "loss": 1, "profit": 1,
    }),
    ("catalyst", {
        "target price": 4, "substantial shareholder": 4, "rights issue": 4,
        "private placement": 4, "share buyback": 4, "takeover": 4,
        "acquisition": 3, "disposal": 3, "contract": 3, "order book": 3,
        "analyst": 2, "coverage": 2, "stake": 2, "merger": 3,
        "joint venture": 2, "upgrade": 2, "downgrade": 2,
    }),
    ("security", {
        "share price": 3, "shares": 2, "securities": 2, "counter": 2,
    }),
    ("malaysia_company", {"berhad": 1, "bhd": 1}),
)

HARD_NOISE_TITLES = {
    "malaysian national news agency", "bernama", "the star", "the edge malaysia",
}


# =============================================================================
# General helpers
# =============================================================================

def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_string(value: Optional[object] = None) -> str:
    ts = pd.to_datetime(value if value is not None else utc_now(), utc=True, errors="coerce")
    if pd.isna(ts):
        return ""
    return ts.strftime("%Y-%m-%d %H:%M:%S%z")


def make_run_id(prefix: str = "RUN") -> str:
    return utc_now().strftime(f"{prefix}_%Y%m%d_%H%M%S")


def stable_hash(value: object, length: int = 12) -> str:
    return hashlib.sha1(str(value or "").encode("utf-8", errors="ignore")).hexdigest()[:length].upper()


def clean_text(value: object) -> str:
    if value is None or (not isinstance(value, (list, dict, tuple)) and pd.isna(value)):
        return ""
    text = html.unescape(str(value))
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def normalize_text(value: object) -> str:
    text = clean_text(value).lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9%$.'\-\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def remove_google_source_suffix(title: str, source: str) -> str:
    title = clean_text(title)
    suffixes = {
        source.lower(), source.replace(" Business", "").lower(),
        source.replace(" Malaysia", "").lower(), "the star", "the edge malaysia", "bernama",
    }
    parts = title.rsplit(" - ", 1)
    if len(parts) == 2 and parts[1].strip().lower() in suffixes:
        return parts[0].strip()
    return title


def title_fingerprint(title: object) -> str:
    stop = {
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "from",
        "with", "by", "at", "as", "is", "are", "be", "this", "that", "malaysia",
    }
    return " ".join(token for token in normalize_text(title).split() if token not in stop)


def normalize_url(url: object) -> str:
    raw = clean_text(url)
    if not raw:
        return ""
    try:
        p = urlparse(raw)
        blocked = {"fbclid", "gclid", "mc_cid", "mc_eid", "oc", "ved", "usg"}
        pairs = [
            (k, v) for k, v in parse_qsl(p.query, keep_blank_values=False)
            if not k.lower().startswith("utm_") and k.lower() not in blocked
        ]
        return urlunparse(((p.scheme or "https").lower(), p.netloc.lower(), p.path.rstrip("/"), "", urlencode(sorted(pairs)), ""))
    except Exception:
        return raw


def derive_urls(raw_url: object) -> Tuple[str, str, str]:
    raw = clean_text(raw_url)
    normal = normalize_url(raw)
    google = raw if "news.google.com" in urlparse(raw).netloc.lower() else ""
    return google, raw, normal


def parse_published(entry: dict) -> pd.Timestamp:
    for key in ("published", "updated", "pubDate", "created"):
        if entry.get(key):
            ts = pd.to_datetime(entry.get(key), utc=True, errors="coerce")
            if pd.notna(ts):
                return ts
    return pd.NaT


def publisher_domain_from_source(source: str) -> str:
    return {
        "Bernama Business": "bernama.com",
        "The Star Business": "thestar.com.my",
        "The Edge Malaysia": "theedgemalaysia.com",
    }.get(source, "")


@contextmanager
def exclusive_lock(path: Path, stale_seconds: int = 7200):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        age = time.time() - path.stat().st_mtime
        if age > stale_seconds:
            path.unlink(missing_ok=True)
        else:
            raise RuntimeError(f"Another news collection run is active: {path}")
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"pid": os.getpid(), "started_at": utc_string()}))
        yield
    finally:
        path.unlink(missing_ok=True)


# =============================================================================
# Article assessment
# =============================================================================

def relevance_score(text: object) -> Tuple[int, str, str]:
    normalized = f" {normalize_text(text)} "
    score = 0
    hits: List[str] = []
    # Count only the strongest phrase in each semantic group to avoid double counting
    # e.g. "net profit" and "profit" or "Bursa Malaysia" and "Bursa".
    for _, phrases in RELEVANCE_GROUPS:
        matched = [(phrase, weight) for phrase, weight in phrases.items() if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", normalized)]
        if matched:
            phrase, weight = max(matched, key=lambda item: (item[1], len(item[0])))
            score += weight
            hits.append(phrase)
    score = min(score, 15)
    label = "High" if score >= 8 else "Medium" if score >= 4 else "Low" if score >= 1 else "Unclear"
    return score, label, ", ".join(hits)


def assess_record(
    *, title: str, summary: str, url: str, published: pd.Timestamp,
    source: NewsSource, score: int,
) -> Tuple[str, int, str]:
    flags: List[str] = []
    normalized_title = normalize_text(title)

    if not normalized_title:
        flags.append("missing_title")
    if not url:
        flags.append("missing_url")
    if pd.isna(published):
        flags.append("missing_published_datetime")
    if normalized_title in HARD_NOISE_TITLES:
        flags.append("source_landing_page")
    if len(normalized_title.split()) < 3:
        flags.append("title_too_short")

    if flags:
        return "REJECTED", 0, ", ".join(flags)

    summary_norm = normalize_text(summary)
    if summary_norm in {normalized_title, f"{normalized_title} the star", f"{normalized_title} bernama"}:
        flags.append("summary_repeats_title")

    if score >= source.minimum_accept_score:
        return "ACCEPTED", 1, ", ".join(flags)
    if source.trusted_business_source:
        flags.append("low_keyword_score_trusted_source")
        return "REVIEW", 0, ", ".join(flags)

    flags.append("below_source_relevance_threshold")
    return "REVIEW", 0, ", ".join(flags)


def build_identity_key(source: str, normalized_url: str, title_fp: str, published_date: str) -> str:
    # Google News redirect URLs are not ideal long-term identifiers. For those links,
    # use publisher + normalized title + date so the same story receives the same ID.
    if normalized_url and "news.google.com" not in urlparse(normalized_url).netloc.lower():
        return f"URL|{normalized_url}"
    return f"TITLE|{source}|{title_fp}|{published_date}"


# =============================================================================
# Fetching
# =============================================================================

def build_rss_url(query: str, lookback_days: int) -> str:
    q = f"({clean_text(query)}) when:{int(lookback_days)}d"
    return f"https://news.google.com/rss/search?q={quote(q)}&hl=en-MY&gl=MY&ceid=MY:en"


def fetch_query(source: NewsSource, query: str, query_index: int, run_id: str, config: CollectionConfig) -> List[dict]:
    rss_url = build_rss_url(query, config.lookback_days)
    collected_at = utc_string()
    feed = feedparser.parse(rss_url)
    fetch_status = "ok"
    if getattr(feed, "bozo", False):
        fetch_status = f"warning: {clean_text(getattr(feed, 'bozo_exception', 'feed parse warning'))}"

    records: List[dict] = []
    for entry in list(getattr(feed, "entries", []))[: config.max_articles_per_query]:
        raw_title = clean_text(entry.get("title", ""))
        title = remove_google_source_suffix(raw_title, source.source)
        summary = clean_text(entry.get("summary", ""))
        raw_url = clean_text(entry.get("link", ""))
        google_url, canonical_url, normalized_url = derive_urls(raw_url)
        published = parse_published(entry)
        published_datetime = utc_string(published)
        published_date = published_datetime[:10] if published_datetime else ""
        title_clean = normalize_text(title)
        summary_clean = normalize_text(summary)
        combined = normalize_text(f"{title} {summary}")
        score, label, hits = relevance_score(combined)
        status, eligible, quality_flags = assess_record(
            title=title, summary=summary, url=canonical_url, published=published,
            source=source, score=score,
        )
        summary_quality = "Repeated title" if "summary_repeats_title" in quality_flags else ("Available" if summary_clean else "Missing")
        fp = title_fingerprint(title)
        identity_key = build_identity_key(source.source, normalized_url, fp, published_date)
        news_id = f"NEWS_{stable_hash(identity_key, 12)}"
        content_hash = stable_hash(f"{title_clean}\n{summary_clean}", 18)

        records.append({
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "news_id": news_id,
            "source": source.source,
            "source_type": source.source_type,
            "query_id": f"{stable_hash(source.source, 5)}_Q{query_index + 1}",
            "source_query": query,
            "rss_url": rss_url,
            "feed_entry_id": clean_text(entry.get("id", entry.get("guid", ""))),
            "publisher_domain": publisher_domain_from_source(source.source),
            "title": title,
            "summary": summary,
            "title_clean": title_clean,
            "summary_clean": summary_clean,
            "clean_text": combined,
            "summary_quality": summary_quality,
            "relevance_score": score,
            "relevance_label": label,
            "relevance_hits": hits,
            "collection_status": status,
            "pipeline_eligible": eligible,
            "quality_flags": quality_flags,
            "published_datetime": published_datetime,
            "published_date": published_date,
            "collected_at": collected_at,
            "url": canonical_url,
            "google_news_url": google_url,
            "canonical_url": canonical_url,
            "normalized_url": normalized_url,
            "title_fingerprint": fp,
            "content_hash": content_hash,
            "identity_key": identity_key,
            "language": source.language,
            "market": source.market,
            "fetch_status": fetch_status,
        })
    return records


def collect_news(config: CollectionConfig) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    run_id = make_run_id()
    all_records: List[dict] = []
    query_counts: Dict[str, int] = {}
    errors: List[str] = []

    for source in [item for item in config.sources if item.enabled]:
        source_total = 0
        for index, query in enumerate(source.queries):
            key = f"{source.source} / query {index + 1}"
            try:
                rows = fetch_query(source, query, index, run_id, config)
                query_counts[key] = len(rows)
                source_total += len(rows)
                all_records.extend(rows)
            except Exception as exc:  # keep other sources running
                query_counts[key] = 0
                errors.append(f"{key}: {exc}")
        print(f"Fetched {source_total} raw entries from {source.source}")

    raw_df = pd.DataFrame(all_records)
    if raw_df.empty:
        raw_df = pd.DataFrame(columns=OUTPUT_COLUMNS)
        retained_df = raw_df.copy()
    else:
        for col in OUTPUT_COLUMNS:
            if col not in raw_df.columns:
                raw_df[col] = ""
        raw_df = raw_df[OUTPUT_COLUMNS]

        # Deduplicate repeated hits from multiple RSS queries. Prefer ACCEPTED over REVIEW,
        # then higher relevance and a better summary.
        status_rank = {"ACCEPTED": 2, "REVIEW": 1, "REJECTED": 0}
        raw_df["_status_rank"] = raw_df["collection_status"].map(status_rank).fillna(0)
        raw_df["_summary_rank"] = raw_df["summary_quality"].eq("Available").astype(int)
        raw_df = raw_df.sort_values(
            ["_status_rank", "relevance_score", "_summary_rank", "published_datetime"],
            ascending=[False, False, False, False],
        )
        raw_df = raw_df.drop_duplicates(subset=["news_id"], keep="first").drop(columns=["_status_rank", "_summary_rank"]).reset_index(drop=True)
        retained_df = raw_df[raw_df["collection_status"].isin(["ACCEPTED", "REVIEW"])].copy().reset_index(drop=True)

    meta = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "trigger_type": config.trigger_type,
        "started_at": utc_string(),
        "lookback_days": config.lookback_days,
        "max_articles_per_query": config.max_articles_per_query,
        "query_counts": query_counts,
        "raw_unique_records": int(len(raw_df)),
        "retained_records": int(len(retained_df)),
        "accepted_records": int((retained_df.get("collection_status", pd.Series(dtype=str)) == "ACCEPTED").sum()),
        "review_records": int((retained_df.get("collection_status", pd.Series(dtype=str)) == "REVIEW").sum()),
        "rejected_records": int((raw_df.get("collection_status", pd.Series(dtype=str)) == "REJECTED").sum()),
        "errors": errors,
    }
    return raw_df, retained_df, meta


def reconcile_news_ids_with_master(retained_df: pd.DataFrame, config: CollectionConfig) -> pd.DataFrame:
    """Reuse existing v2/v3 news IDs when the same article already exists in history."""
    if retained_df.empty or not config.master_csv.exists():
        return retained_df
    try:
        master = pd.read_csv(config.master_csv, dtype=str).fillna("")
    except Exception:
        return retained_df
    if master.empty or "news_id" not in master.columns:
        return retained_df

    url_map = {}
    title_date_map = {}
    hash_map = {}
    for _, old in master.iterrows():
        old_id = str(old.get("news_id", "")).strip()
        if not old_id:
            continue
        old_url = str(old.get("normalized_url", old.get("url", ""))).strip()
        if old_url and "news.google.com" not in old_url:
            url_map.setdefault(old_url, old_id)
        key = f"{old.get('source','')}|{old.get('title_fingerprint','')}|{old.get('published_date','')}"
        if str(old.get("title_fingerprint", "")).strip():
            title_date_map.setdefault(key, old_id)
        old_hash = str(old.get("content_hash", "")).strip()
        if old_hash:
            hash_map.setdefault(old_hash, old_id)

    result = retained_df.copy()
    for idx, row in result.iterrows():
        existing_id = None
        url = str(row.get("normalized_url", "")).strip()
        if url and "news.google.com" not in url:
            existing_id = url_map.get(url)
        if not existing_id:
            key = f"{row.get('source','')}|{row.get('title_fingerprint','')}|{row.get('published_date','')}"
            existing_id = title_date_map.get(key)
        if not existing_id:
            existing_id = hash_map.get(str(row.get("content_hash", "")).strip())
        if existing_id:
            result.at[idx, "news_id"] = existing_id
    return result


# =============================================================================
# Persistence
# =============================================================================

def ensure_dirs(config: CollectionConfig) -> None:
    for p in (config.latest_dir, config.archive_dir, config.master_dir, config.database_dir):
        p.mkdir(parents=True, exist_ok=True)


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def save_snapshots(raw_df: pd.DataFrame, retained_df: pd.DataFrame, meta: dict, config: CollectionConfig) -> Dict[str, str]:
    ensure_dirs(config)
    review_df = retained_df[retained_df.get("collection_status", pd.Series(dtype=str)).eq("REVIEW")].copy()
    archive_prefix = config.archive_dir / meta["run_id"]

    atomic_write_csv(raw_df, config.latest_raw_csv)
    atomic_write_csv(retained_df, config.latest_csv)
    atomic_write_csv(retained_df, config.root_latest_csv)
    atomic_write_csv(review_df, config.latest_review_csv)
    atomic_write_csv(raw_df, Path(f"{archive_prefix}_collected_news_raw.csv"))
    atomic_write_csv(retained_df, Path(f"{archive_prefix}_collected_news.csv"))

    meta_path = config.latest_dir / "news_collection_run_meta.json"
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_meta, meta_path)

    return {
        "root_latest_csv": str(config.root_latest_csv),
        "latest_csv": str(config.latest_csv),
        "latest_raw_csv": str(config.latest_raw_csv),
        "latest_review_csv": str(config.latest_review_csv),
        "archive_csv": str(Path(f"{archive_prefix}_collected_news.csv")),
    }


def update_master(retained_df: pd.DataFrame, config: CollectionConfig) -> Dict[str, int | str]:
    tracking = ["first_seen_at", "last_seen_at", "seen_count", "first_seen_run_id", "last_seen_run_id"]
    if config.master_csv.exists():
        master = pd.read_csv(config.master_csv, dtype=str).fillna("")
    else:
        master = pd.DataFrame(columns=OUTPUT_COLUMNS + tracking)

    for col in OUTPUT_COLUMNS + tracking:
        if col not in master.columns:
            master[col] = ""

    existing = {str(v): i for i, v in master.get("news_id", pd.Series(dtype=str)).items() if str(v)}
    now_seen = utc_string()
    new_count = 0
    update_count = 0

    for _, row in retained_df.fillna("").iterrows():
        news_id = str(row.get("news_id", ""))
        if not news_id:
            continue
        if news_id in existing:
            idx = existing[news_id]
            update_count += 1
            for col in OUTPUT_COLUMNS:
                value = row.get(col, "")
                if str(value).strip():
                    master.at[idx, col] = value
            master.at[idx, "last_seen_at"] = now_seen
            master.at[idx, "last_seen_run_id"] = row.get("run_id", "")
            try:
                master.at[idx, "seen_count"] = str(int(float(master.at[idx, "seen_count"] or 0)) + 1)
            except Exception:
                master.at[idx, "seen_count"] = "1"
        else:
            new = row.to_dict()
            new.update({
                "first_seen_at": now_seen, "last_seen_at": now_seen, "seen_count": "1",
                "first_seen_run_id": row.get("run_id", ""), "last_seen_run_id": row.get("run_id", ""),
            })
            master = pd.concat([master, pd.DataFrame([new])], ignore_index=True)
            existing[news_id] = len(master) - 1
            new_count += 1

    atomic_write_csv(master[OUTPUT_COLUMNS + tracking], config.master_csv)
    return {
        "master_csv": str(config.master_csv),
        "new_articles": new_count,
        "updated_articles": update_count,
        "total_master_articles": int(len(master)),
    }


def _ensure_sqlite_columns(conn: sqlite3.Connection, table: str, columns: Dict[str, str]) -> None:
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    for name, sql_type in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")


def init_database(config: CollectionConfig) -> None:
    ensure_dirs(config)
    with sqlite3.connect(config.db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS collection_runs (
                run_id TEXT PRIMARY KEY, schema_version TEXT, trigger_type TEXT,
                started_at TEXT, completed_at TEXT, lookback_days INTEGER,
                max_articles_per_query INTEGER, query_counts_json TEXT,
                raw_unique_records INTEGER, retained_records INTEGER,
                accepted_records INTEGER, review_records INTEGER,
                rejected_records INTEGER, errors_json TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS articles (
                news_id TEXT PRIMARY KEY, schema_version TEXT, source TEXT, source_type TEXT,
                query_id TEXT, source_query TEXT, rss_url TEXT, feed_entry_id TEXT,
                publisher_domain TEXT, title TEXT, summary TEXT, title_clean TEXT,
                summary_clean TEXT, clean_text TEXT, summary_quality TEXT,
                relevance_score REAL, relevance_label TEXT, relevance_hits TEXT,
                collection_status TEXT, pipeline_eligible INTEGER, quality_flags TEXT,
                published_datetime TEXT, published_date TEXT, url TEXT,
                google_news_url TEXT, canonical_url TEXT, normalized_url TEXT,
                title_fingerprint TEXT, content_hash TEXT, identity_key TEXT,
                language TEXT, market TEXT, first_seen_at TEXT, last_seen_at TEXT,
                seen_count INTEGER DEFAULT 1, first_seen_run_id TEXT, last_seen_run_id TEXT,
                raw_json TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS article_run_links (
                run_id TEXT, news_id TEXT, collected_at TEXT, fetch_status TEXT,
                collection_status TEXT, pipeline_eligible INTEGER,
                PRIMARY KEY (run_id, news_id)
            )
        """)
        _ensure_sqlite_columns(conn, "collection_runs", {
            "schema_version": "TEXT", "completed_at": "TEXT",
            "max_articles_per_query": "INTEGER", "query_counts_json": "TEXT",
            "raw_unique_records": "INTEGER", "retained_records": "INTEGER",
            "accepted_records": "INTEGER", "review_records": "INTEGER",
            "rejected_records": "INTEGER", "errors_json": "TEXT",
        })
        _ensure_sqlite_columns(conn, "articles", {
            "schema_version": "TEXT", "query_id": "TEXT", "feed_entry_id": "TEXT",
            "publisher_domain": "TEXT", "summary_quality": "TEXT",
            "collection_status": "TEXT", "pipeline_eligible": "INTEGER",
            "quality_flags": "TEXT", "identity_key": "TEXT",
            "first_seen_run_id": "TEXT", "last_seen_run_id": "TEXT",
        })
        _ensure_sqlite_columns(conn, "article_run_links", {
            "collection_status": "TEXT", "pipeline_eligible": "INTEGER",
        })


def save_database(retained_df: pd.DataFrame, meta: dict, config: CollectionConfig) -> Dict[str, int | str]:
    init_database(config)
    new_count = 0
    existing_count = 0
    with sqlite3.connect(config.db_path) as conn:
        conn.execute("PRAGMA foreign_keys=ON")

        # Insert the parent collection run before article_run_links.
        # Older databases may enforce a foreign key from article_run_links.run_id
        # to collection_runs.run_id, so inserting links first causes IntegrityError.
        conn.execute("""
            INSERT OR REPLACE INTO collection_runs (
                run_id, schema_version, trigger_type, started_at, completed_at, lookback_days,
                max_articles_per_query, query_counts_json, raw_unique_records, retained_records,
                accepted_records, review_records, rejected_records, errors_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            meta["run_id"], SCHEMA_VERSION, meta["trigger_type"], meta["started_at"], utc_string(),
            meta["lookback_days"], meta["max_articles_per_query"],
            json.dumps(meta["query_counts"], ensure_ascii=False),
            meta["raw_unique_records"], meta["retained_records"], meta["accepted_records"],
            meta["review_records"], meta["rejected_records"],
            json.dumps(meta["errors"], ensure_ascii=False),
        ))

        for _, row in retained_df.fillna("").iterrows():
            news_id = str(row.get("news_id", ""))
            if not news_id:
                continue
            exists = conn.execute("SELECT 1 FROM articles WHERE news_id=?", (news_id,)).fetchone() is not None
            new_count += 0 if exists else 1
            existing_count += 1 if exists else 0
            now_seen = utc_string()
            values = [
                news_id, row.get("schema_version", SCHEMA_VERSION), row.get("source", ""), row.get("source_type", ""),
                row.get("query_id", ""), row.get("source_query", ""), row.get("rss_url", ""), row.get("feed_entry_id", ""),
                row.get("publisher_domain", ""), row.get("title", ""), row.get("summary", ""), row.get("title_clean", ""),
                row.get("summary_clean", ""), row.get("clean_text", ""), row.get("summary_quality", ""),
                float(row.get("relevance_score", 0) or 0), row.get("relevance_label", ""), row.get("relevance_hits", ""),
                row.get("collection_status", ""), int(float(row.get("pipeline_eligible", 0) or 0)), row.get("quality_flags", ""),
                row.get("published_datetime", ""), row.get("published_date", ""), row.get("url", ""),
                row.get("google_news_url", ""), row.get("canonical_url", ""), row.get("normalized_url", ""),
                row.get("title_fingerprint", ""), row.get("content_hash", ""), row.get("identity_key", ""),
                row.get("language", ""), row.get("market", ""), now_seen, now_seen,
                1, row.get("run_id", ""), row.get("run_id", ""), json.dumps(row.to_dict(), ensure_ascii=False, default=str),
            ]
            conn.execute("""
                INSERT INTO articles (
                    news_id, schema_version, source, source_type, query_id, source_query, rss_url,
                    feed_entry_id, publisher_domain, title, summary, title_clean, summary_clean,
                    clean_text, summary_quality, relevance_score, relevance_label, relevance_hits,
                    collection_status, pipeline_eligible, quality_flags, published_datetime,
                    published_date, url, google_news_url, canonical_url, normalized_url,
                    title_fingerprint, content_hash, identity_key, language, market,
                    first_seen_at, last_seen_at, seen_count, first_seen_run_id,
                    last_seen_run_id, raw_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(news_id) DO UPDATE SET
                    schema_version=excluded.schema_version, source=excluded.source,
                    source_type=excluded.source_type, query_id=excluded.query_id,
                    source_query=excluded.source_query, rss_url=excluded.rss_url,
                    feed_entry_id=excluded.feed_entry_id, publisher_domain=excluded.publisher_domain,
                    title=excluded.title, summary=excluded.summary, title_clean=excluded.title_clean,
                    summary_clean=excluded.summary_clean, clean_text=excluded.clean_text,
                    summary_quality=excluded.summary_quality, relevance_score=excluded.relevance_score,
                    relevance_label=excluded.relevance_label, relevance_hits=excluded.relevance_hits,
                    collection_status=excluded.collection_status, pipeline_eligible=excluded.pipeline_eligible,
                    quality_flags=excluded.quality_flags, published_datetime=excluded.published_datetime,
                    published_date=excluded.published_date, url=excluded.url,
                    google_news_url=excluded.google_news_url, canonical_url=excluded.canonical_url,
                    normalized_url=excluded.normalized_url, title_fingerprint=excluded.title_fingerprint,
                    content_hash=excluded.content_hash, identity_key=excluded.identity_key,
                    language=excluded.language, market=excluded.market,
                    last_seen_at=excluded.last_seen_at, seen_count=articles.seen_count+1,
                    last_seen_run_id=excluded.last_seen_run_id, raw_json=excluded.raw_json
            """, values)
            conn.execute("""
                INSERT OR REPLACE INTO article_run_links
                (run_id, news_id, collected_at, fetch_status, collection_status, pipeline_eligible)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                meta["run_id"], news_id, row.get("collected_at", ""), row.get("fetch_status", ""),
                row.get("collection_status", ""), int(float(row.get("pipeline_eligible", 0) or 0)),
            ))


    return {
        "database": str(config.db_path),
        "new_articles": new_count,
        "existing_articles": existing_count,
    }


def quality_summary(retained_df: pd.DataFrame) -> dict:
    if retained_df.empty:
        return {"total_records": 0}
    dates = pd.to_datetime(retained_df["published_datetime"], utc=True, errors="coerce")
    return {
        "total_records": int(len(retained_df)),
        "source_counts": retained_df["source"].value_counts().to_dict(),
        "status_counts": retained_df["collection_status"].value_counts().to_dict(),
        "relevance_counts": retained_df["relevance_label"].value_counts().to_dict(),
        "missing_title": int(retained_df["title"].fillna("").eq("").sum()),
        "missing_url": int(retained_df["url"].fillna("").eq("").sum()),
        "missing_published_datetime": int(dates.isna().sum()),
        "earliest_published_date": str(dates.min().date()) if dates.notna().any() else "",
        "latest_published_date": str(dates.max().date()) if dates.notna().any() else "",
        "google_news_url_count": int(retained_df["google_news_url"].fillna("").ne("").sum()),
    }


# =============================================================================
# Public pipeline
# =============================================================================

def run_news_collection_pipeline(
    trigger_type: str = "manual",
    lookback_days: int = 7,
    max_articles_per_query: int = 50,
    project_root: Path | str = Path("."),
    save_to_database: bool = True,
    update_master_history: bool = True,
) -> Tuple[pd.DataFrame, dict]:
    config = CollectionConfig(
        project_root=project_root,
        trigger_type=trigger_type,
        lookback_days=lookback_days,
        max_articles_per_query=max_articles_per_query,
        save_database=save_to_database,
        update_master=update_master_history,
    )
    ensure_dirs(config)
    with exclusive_lock(config.lock_path, config.lock_timeout_seconds):
        raw_df, retained_df, meta = collect_news(config)
        retained_df = reconcile_news_ids_with_master(retained_df, config)
        retained_df = retained_df.drop_duplicates(subset=["news_id"], keep="first").reset_index(drop=True)
        meta["retained_records"] = int(len(retained_df))
        meta["accepted_records"] = int(retained_df["collection_status"].eq("ACCEPTED").sum()) if not retained_df.empty else 0
        meta["review_records"] = int(retained_df["collection_status"].eq("REVIEW").sum()) if not retained_df.empty else 0
        meta["quality"] = quality_summary(retained_df)
        meta["saved_files"] = save_snapshots(raw_df, retained_df, meta, config)
        meta["master_info"] = update_master(retained_df, config) if update_master_history else {}
        meta["database_info"] = save_database(retained_df, meta, config) if save_to_database else {}
        meta["completed_at"] = utc_string()

    print("=" * 72)
    print("01 News Collection v3 completed")
    print("=" * 72)
    print(f"Run ID: {meta['run_id']} | Trigger: {meta['trigger_type']}")
    print(f"Raw unique: {meta['raw_unique_records']} | Retained: {meta['retained_records']}")
    print(f"Accepted: {meta['accepted_records']} | Review: {meta['review_records']} | Rejected: {meta['rejected_records']}")
    print(f"Master total: {meta.get('master_info', {}).get('total_master_articles', 0)}")
    print(f"Database new: {meta.get('database_info', {}).get('new_articles', 0)} | Existing: {meta.get('database_info', {}).get('existing_articles', 0)}")
    if meta["errors"]:
        print("Warnings:")
        for item in meta["errors"]:
            print(f"- {item}")
    print("=" * 72)
    return retained_df, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run News Collection Pipeline v3")
    parser.add_argument("--trigger", choices=["manual", "scheduled"], default="manual")
    parser.add_argument("--lookback-days", type=int, default=7)
    parser.add_argument("--max-per-query", type=int, default=50)
    args = parser.parse_args()
    run_news_collection_pipeline(
        trigger_type=args.trigger,
        lookback_days=args.lookback_days,
        max_articles_per_query=args.max_per_query,
    )
