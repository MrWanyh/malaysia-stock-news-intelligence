"""
Stage 05 — Historical Price Reaction / Event Study
Malaysia Stock Intelligence

Baseline methodology (locked for v1):
- Market-adjusted abnormal return: AR = stock_return - market_return
- Benchmark: FTSE Bursa Malaysia KLCI (^KLSE)
- Estimation window: 60 abnormal-return observations ending 5 trading days before t0
- Event window: t0, t+1, t+2 (3 trading days)
- 3-day CAR threshold: 1.5 * historical_AR_volatility * sqrt(3)
- Ground truth: UP / DOWN / NEUTRAL
- Incremental status: NEW / ACTIVE / COMPLETED / DATA_ISSUE

The module is intentionally defensive: it auto-discovers common Stage-04 CSV/SQLite
outputs, preserves historical records, and never deletes the project database.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:  # pragma: no cover - user environment dependent
    yf = None


SCHEMA_VERSION = "05_PRICE_REACTION_V1_4"
KL_TZ = ZoneInfo("Asia/Kuala_Lumpur")
UTC = timezone.utc


@dataclass
class PriceReactionConfig:
    project_root: Path | str = Path(".")
    benchmark_ticker: str = "^KLSE"
    estimation_days: int = 60
    pre_event_gap_days: int = 5
    event_days: int = 3  # t0, t+1, t+2
    threshold_multiplier: float = 1.5
    market_open_hour: int = 9
    market_open_minute: int = 0
    market_close_hour: int = 17
    market_close_minute: int = 0
    history_calendar_buffer_days: int = 150
    future_calendar_buffer_days: int = 10
    min_estimation_observations: int = 45
    extreme_return_review_threshold: float = 0.60
    request_pause_seconds: float = 0.20
    download_retries: int = 2
    save_database: bool = True
    save_root_compatibility_csv: bool = True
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
    def master_dir(self) -> Path:
        return self.data_dir / "master"

    @property
    def archive_dir(self) -> Path:
        return self.data_dir / "archive"

    @property
    def database_dir(self) -> Path:
        return self.data_dir / "database"

    @property
    def db_path(self) -> Path:
        return self.database_dir / "stock_intelligence.db"

    @property
    def latest_output_path(self) -> Path:
        return self.latest_dir / "news_price_linkage.csv"

    @property
    def master_output_path(self) -> Path:
        return self.master_dir / "news_price_linkage_master.csv"

    @property
    def latest_daily_path(self) -> Path:
        return self.latest_dir / "price_reaction_daily.csv"

    @property
    def master_daily_path(self) -> Path:
        return self.master_dir / "price_reaction_daily_master.csv"

    @property
    def schema_path(self) -> Path:
        return self.master_dir / "price_reaction_schema.json"

    @property
    def lock_path(self) -> Path:
        return self.data_dir / ".price_reaction.lock"


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------

def utc_string() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def stable_hash(value: object, length: int = 16) -> str:
    return hashlib.sha1(str(value or "").encode("utf-8", errors="ignore")).hexdigest()[:length].upper()


def clean_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value).strip()


def clean_upper(value: object) -> str:
    return clean_text(value).upper()


def safe_float(value: object, default: float = np.nan) -> float:
    try:
        result = float(value)
        return result if np.isfinite(result) else default
    except Exception:
        return default


def safe_read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def ensure_directories(config: PriceReactionConfig) -> None:
    for path in (config.latest_dir, config.master_dir, config.archive_dir, config.database_dir):
        path.mkdir(parents=True, exist_ok=True)


class ExclusiveLock:
    """Small cross-process lock to avoid overlapping scheduled Stage-05 runs."""

    def __init__(self, path: Path, timeout_seconds: int = 7200):
        self.path = path
        self.timeout_seconds = timeout_seconds
        self.acquired = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            age = time.time() - self.path.stat().st_mtime
            if age > self.timeout_seconds:
                self.path.unlink(missing_ok=True)
            else:
                raise RuntimeError(
                    f"Stage 05 lock already exists: {self.path}. "
                    "Another run may still be active."
                )
        fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"pid={os.getpid()} created={utc_string()}".encode("utf-8"))
        os.close(fd)
        self.acquired = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.acquired:
            self.path.unlink(missing_ok=True)


# -----------------------------------------------------------------------------
# Stage 04 input discovery and normalization
# -----------------------------------------------------------------------------

STAGE04_CSV_CANDIDATES = [
    "data/latest/company_sentiment_results_v2.csv",
    "data/master/company_sentiment_results_v2.csv",
    "company_sentiment_results_v2.csv",
    "data/latest/news_stock_sentiment.csv",
    "data/master/news_stock_sentiment_master.csv",
    "data/latest/company_sentiment.csv",
    "data/master/company_sentiment_master.csv",
    "data/latest/news_company_sentiment.csv",
    "data/master/news_company_sentiment_master.csv",
    "news_stock_sentiment.csv",
]

STAGE04_SQLITE_TABLE_CANDIDATES = [
    "news_company_sentiment_v2",
    "news_company_sentiment_v2_master",
    "news_stock_sentiment",
    "news_stock_sentiment_master",
    "company_sentiment",
    "company_sentiment_master",
    "news_company_sentiment",
    "news_company_sentiment_master",
    "sentiment_results",
    "sentiment_results_master",
]

COLUMN_ALIASES = {
    "news_id": ["news_id", "article_news_id", "article_id"],
    "group_id": ["group_id", "news_group_id", "story_group_id"],
    "primary_news_id": ["primary_news_id", "canonical_news_id"],
    "relation_to_primary": ["relation_to_primary", "relation_type", "group_relation"],
    "security_id": ["security_id", "instrument_id", "company_security_id"],
    "company_name": ["company_name", "matched_company", "target_company", "issuer_name"],
    "stock_code": ["stock_code", "bursa_code", "code"],
    "yahoo_ticker": ["yahoo_ticker", "ticker", "yahoo_symbol"],
    "published_datetime": ["published_datetime", "published_at", "publication_datetime", "news_datetime"],
    "sentiment_label": ["sentiment_label", "final_sentiment", "company_sentiment", "prediction"],
    "sentiment_score": ["sentiment_score", "confidence_score", "sentiment_confidence"],
    "match_tier": ["match_tier", "target_tier", "mapping_tier"],
    "subject_type": ["subject_type", "subject_class", "target_role"],
    "listing_status": ["listing_status", "security_status"],
    "listing_date": ["listing_date", "first_trade_date"],
    "title": ["title", "news_title", "article_title"],
    "source": ["source", "news_source"],
    "url": ["url", "news_url"],
}


def _rename_aliases(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    lowered = {str(c).lower(): c for c in result.columns}
    rename = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in result.columns:
            continue
        for alias in aliases:
            original = lowered.get(alias.lower())
            if original is not None:
                rename[original] = canonical
                break
    return result.rename(columns=rename)


def _stage04_quality_score(df: pd.DataFrame) -> int:
    cols = set(_rename_aliases(df.head(0)).columns)
    score = 0
    for required, weight in [
        ("news_id", 4), ("yahoo_ticker", 5), ("published_datetime", 5),
        ("security_id", 3), ("company_name", 2), ("sentiment_label", 3),
    ]:
        if required in cols:
            score += weight
    return score


def discover_stage04_input(config: PriceReactionConfig) -> Tuple[pd.DataFrame, str]:
    candidates: List[Tuple[int, pd.DataFrame, str]] = []

    # Prefer known SQLite tables because they are the project's primary historical store.
    if config.db_path.exists():
        try:
            with sqlite3.connect(config.db_path) as conn:
                tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table'", conn)["name"].tolist()
                preferred = [t for t in STAGE04_SQLITE_TABLE_CANDIDATES if t in tables]
                fallback = [
                    t for t in tables
                    if "sentiment" in t.lower()
                    and not any(bad in t.lower() for bad in ["holdout", "eval", "confusion", "metric", "run"])
                ]
                for table in dict.fromkeys(preferred + fallback):
                    try:
                        df = pd.read_sql_query(f'SELECT * FROM "{table}"', conn)
                        score = _stage04_quality_score(df)
                        if score >= 12 and not df.empty:
                            candidates.append((score + (3 if table in preferred else 0), df, f"sqlite:{table}"))
                    except Exception:
                        continue
        except Exception:
            pass

    # CSV fallback / compatibility.
    for rel in STAGE04_CSV_CANDIDATES:
        path = config.root() / rel
        if path.exists():
            df = safe_read_csv(path)
            score = _stage04_quality_score(df)
            if score >= 12 and not df.empty:
                candidates.append((score, df, f"csv:{path}"))

    if not candidates:
        raise FileNotFoundError(
            "Could not locate a Stage-04 sentiment output with news_id, yahoo_ticker, "
            "published_datetime, and company identity fields. Run Stage 04 first or add "
            "its CSV/table name to STAGE04_CSV_CANDIDATES / STAGE04_SQLITE_TABLE_CANDIDATES."
        )

    candidates.sort(key=lambda x: (x[0], len(x[1])), reverse=True)
    _, df, source = candidates[0]
    return df, source


def parse_kl_datetime(value: object) -> pd.Timestamp:
    if value is None or clean_text(value) == "":
        return pd.NaT
    try:
        ts = pd.Timestamp(value)
        if pd.isna(ts):
            return pd.NaT
        if ts.tzinfo is None:
            return ts.tz_localize(KL_TZ)
        return ts.tz_convert(KL_TZ)
    except Exception:
        # Second attempt through pandas parser.
        ts = pd.to_datetime(value, errors="coerce", utc=True)
        if pd.isna(ts):
            return pd.NaT
        return pd.Timestamp(ts).tz_convert(KL_TZ)


def normalize_stage04(df: pd.DataFrame) -> pd.DataFrame:
    result = _rename_aliases(df).copy()
    for col in COLUMN_ALIASES:
        if col not in result.columns:
            result[col] = ""

    result["news_id"] = result["news_id"].map(clean_text)
    result["security_id"] = result["security_id"].map(clean_text)
    result["company_name"] = result["company_name"].map(clean_text)
    result["stock_code"] = result["stock_code"].map(clean_text)
    result["yahoo_ticker"] = result["yahoo_ticker"].map(clean_text).str.upper()
    result["sentiment_label"] = result["sentiment_label"].map(clean_upper)
    result["published_datetime_kl"] = result["published_datetime"].map(parse_kl_datetime)

    # Defensive eligibility gates if Stage 04 carried matching metadata forward.
    if result["match_tier"].astype(str).str.strip().ne("").any():
        allowed = {"CONFIRMED", "STRONG", "IPO_MATCH"}
        result = result[result["match_tier"].map(clean_upper).isin(allowed)].copy()
    if result["subject_type"].astype(str).str.strip().ne("").any():
        excluded_subjects = {"ANALYST", "MARKET_CONTEXT", "DERIVATIVE", "MENTION_ONLY", "SECTOR_ONLY"}
        result = result[~result["subject_type"].map(clean_upper).isin(excluded_subjects)].copy()

    # Stage 05 requires a listed-price ticker. Upcoming IPO rows remain visible in Stage 04
    # but cannot produce a price reaction until a ticker has trading history.
    result["stage05_input_status"] = "ELIGIBLE"
    result.loc[result["news_id"].eq(""), "stage05_input_status"] = "MISSING_NEWS_ID"
    result.loc[result["yahoo_ticker"].eq(""), "stage05_input_status"] = "NO_PRICE_TICKER"
    result.loc[result["published_datetime_kl"].isna(), "stage05_input_status"] = "INVALID_PUBLISHED_DATETIME"

    # Exact RSS duplicates should not become separate price events.
    exact_dup = result["relation_to_primary"].map(clean_upper).isin({"EXACT DUPLICATE", "DUPLICATE"})
    result.loc[exact_dup, "stage05_input_status"] = "EXACT_DUPLICATE_SKIPPED"

    result = result.drop_duplicates(
        subset=["news_id", "security_id", "yahoo_ticker"], keep="last"
    ).reset_index(drop=True)
    return result


# -----------------------------------------------------------------------------
# Price download and trading-date alignment
# -----------------------------------------------------------------------------

def _normalize_history_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "close"])
    x = df.copy()
    if isinstance(x.columns, pd.MultiIndex):
        # yfinance may return either (Price, Ticker) or (Ticker, Price).
        close_series = None
        for col in x.columns:
            pieces = [str(v) for v in col]
            if "Close" in pieces and ticker in pieces:
                close_series = x[col]
                break
        if close_series is None:
            for col in x.columns:
                if "Close" in [str(v) for v in col]:
                    close_series = x[col]
                    break
        if close_series is None:
            return pd.DataFrame(columns=["date", "close"])
        x = close_series.to_frame("close")
    else:
        close_col = "Close" if "Close" in x.columns else ("Adj Close" if "Adj Close" in x.columns else None)
        if close_col is None:
            return pd.DataFrame(columns=["date", "close"])
        x = x[[close_col]].rename(columns={close_col: "close"})

    idx = pd.to_datetime(x.index, errors="coerce")
    # Daily yfinance indexes can be tz-naive or exchange-local; only the trading date matters.
    x = x.assign(date=pd.Series(idx, index=x.index).dt.date.values)
    x["close"] = pd.to_numeric(x["close"], errors="coerce")
    x = x.dropna(subset=["date", "close"]).drop_duplicates("date", keep="last")
    return x[["date", "close"]].sort_values("date").reset_index(drop=True)


def download_history(
    ticker: str,
    start_date,
    end_date,
    config: PriceReactionConfig,
) -> pd.DataFrame:
    if yf is None:
        raise ImportError(
            "Stage 05 requires yfinance. In Jupyter run: %pip install -U yfinance, then restart the kernel."
        )
    last_error = None
    for attempt in range(config.download_retries + 1):
        try:
            raw = yf.download(
                ticker,
                start=str(start_date),
                end=str(end_date),
                interval="1d",
                auto_adjust=True,
                repair=True,
                actions=False,
                progress=False,
                threads=False,
                timeout=20,
                multi_level_index=True,
            )
            clean = _normalize_history_columns(raw, ticker)
            if not clean.empty:
                return clean
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = exc
        time.sleep(config.request_pause_seconds * (attempt + 1))
    if last_error:
        print(f"[WARN] {ticker}: {last_error}")
    return pd.DataFrame(columns=["date", "close"])


def build_price_cache(events: pd.DataFrame, config: PriceReactionConfig) -> Tuple[Dict[str, pd.DataFrame], dict]:
    eligible = events[events["stage05_input_status"].eq("ELIGIBLE")].copy()
    if eligible.empty:
        return {}, {"downloaded": 0, "failed": 0, "tickers": []}

    min_pub = eligible["published_datetime_kl"].min()
    max_pub = eligible["published_datetime_kl"].max()
    start_date = (min_pub.date() - timedelta(days=config.history_calendar_buffer_days))
    today_kl = datetime.now(KL_TZ).date()
    desired_end = max(max_pub.date(), today_kl) + timedelta(days=config.future_calendar_buffer_days)
    # yfinance end is exclusive.
    end_date = desired_end + timedelta(days=1)

    tickers = sorted(set(eligible["yahoo_ticker"].dropna().astype(str)))
    if config.benchmark_ticker not in tickers:
        tickers.append(config.benchmark_ticker)

    cache: Dict[str, pd.DataFrame] = {}
    failed = []
    for i, ticker in enumerate(tickers, 1):
        print(f"Downloading {i}/{len(tickers)}: {ticker}")
        hist = download_history(ticker, start_date, end_date, config)
        cache[ticker] = hist
        if hist.empty:
            failed.append(ticker)
        time.sleep(config.request_pause_seconds)

    return cache, {
        "downloaded": len(tickers) - len(failed),
        "failed": len(failed),
        "failed_tickers": failed,
        "tickers": tickers,
        "start_date": str(start_date),
        "end_date_exclusive": str(end_date),
    }


def next_trading_date(
    published_kl: pd.Timestamp,
    benchmark_dates: Sequence,
    config: PriceReactionConfig,
) -> Tuple[Optional[object], str]:
    """Align publication time to the daily-data event date.

    With daily close data, a pre-open or intraday article is assigned to the same
    trading date; an after-close/non-trading-day article is assigned to the next
    trading date. Intraday articles are explicitly flagged because the t0 close-to-close
    return contains some pre-publication trading and should be described as a daily-data
    approximation rather than a causal intraday reaction.
    """
    if pd.isna(published_kl):
        return None, "INVALID_DATETIME"
    dates = list(benchmark_dates)
    if not dates:
        return None, "NO_BENCHMARK_CALENDAR"

    pub_date = published_kl.date()
    open_tuple = (config.market_open_hour, config.market_open_minute)
    close_tuple = (config.market_close_hour, config.market_close_minute)
    pub_tuple = (published_kl.hour, published_kl.minute)
    date_set = set(dates)

    if pub_date in date_set:
        if pub_tuple < open_tuple:
            return pub_date, "PRE_OPEN_SAME_TRADING_DAY"
        if pub_tuple < close_tuple:
            return pub_date, "INTRADAY_SAME_TRADING_DAY_DAILY_DATA"

    later = [d for d in dates if d > pub_date]
    if later:
        if pub_date in date_set:
            return later[0], "AFTER_CLOSE_NEXT_TRADING_DAY"
        return later[0], "NON_TRADING_DAY_NEXT_TRADING_DAY"
    return None, "WAITING_FOR_NEXT_TRADING_DAY"


# -----------------------------------------------------------------------------
# Event-study calculations
# -----------------------------------------------------------------------------

def _close_map(df: pd.DataFrame) -> Dict[object, float]:
    if df.empty:
        return {}
    return dict(zip(df["date"], pd.to_numeric(df["close"], errors="coerce")))


def _trading_dates(df: pd.DataFrame) -> List[object]:
    return list(df["date"].dropna().sort_values().unique()) if not df.empty else []


def _pct_return(current: float, previous: float) -> float:
    if not np.isfinite(current) or not np.isfinite(previous) or previous == 0:
        return np.nan
    return current / previous - 1.0


def compute_pre_event_ar_volatility(
    ticker_history: pd.DataFrame,
    benchmark_history: pd.DataFrame,
    t0_date,
    config: PriceReactionConfig,
) -> Tuple[float, int]:
    stock = ticker_history.copy().set_index("date")["close"].astype(float)
    market = benchmark_history.copy().set_index("date")["close"].astype(float)
    joined = pd.concat([stock.rename("stock"), market.rename("market")], axis=1).dropna().sort_index()
    joined = joined[joined.index < t0_date]
    if len(joined) < config.pre_event_gap_days + config.min_estimation_observations + 1:
        return np.nan, 0

    returns = joined.pct_change().dropna()
    returns["ar"] = returns["stock"] - returns["market"]
    if config.pre_event_gap_days > 0:
        returns = returns.iloc[:-config.pre_event_gap_days]
    estimation = returns.tail(config.estimation_days)["ar"].dropna()
    if len(estimation) < config.min_estimation_observations:
        return np.nan, int(len(estimation))
    return float(estimation.std(ddof=1)), int(len(estimation))


def analyze_event(
    row: pd.Series,
    stock_history: pd.DataFrame,
    benchmark_history: pd.DataFrame,
    config: PriceReactionConfig,
) -> Tuple[dict, List[dict]]:
    now = utc_string()
    pub = row["published_datetime_kl"]
    bench_dates = _trading_dates(benchmark_history)
    t0, alignment = next_trading_date(pub, bench_dates, config)

    base = {
        "news_id": row.get("news_id", ""),
        "group_id": row.get("group_id", ""),
        "security_id": row.get("security_id", ""),
        "company_name": row.get("company_name", ""),
        "stock_code": row.get("stock_code", ""),
        "yahoo_ticker": row.get("yahoo_ticker", ""),
        "title": row.get("title", ""),
        "source": row.get("source", ""),
        "url": row.get("url", ""),
        "listing_status": row.get("listing_status", ""),
        "listing_date": row.get("listing_date", ""),
        "sentiment_label": row.get("sentiment_label", ""),
        "sentiment_score": row.get("sentiment_score", np.nan),
        "published_datetime": row.get("published_datetime", ""),
        "published_datetime_kl": None if pd.isna(pub) else pub.isoformat(),
        "event_date": "" if t0 is None else str(t0),
        "event_alignment": alignment,
        "benchmark_ticker": config.benchmark_ticker,
        "estimation_days": config.estimation_days,
        "pre_event_gap_days": config.pre_event_gap_days,
        "event_window": f"[0,+{config.event_days - 1}]",
        "threshold_multiplier": config.threshold_multiplier,
        "methodology_version": SCHEMA_VERSION,
        "updated_at": now,
    }

    # Stable identity: same grouped story + company + aligned trading date collapses same-day coverage,
    # while a materially later update can become a new event on its later trading day.
    canonical_story = clean_text(row.get("group_id", "")) or clean_text(row.get("news_id", ""))
    event_identity = f"{canonical_story}|{row.get('security_id','')}|{row.get('yahoo_ticker','')}|{t0 or 'PENDING'}"
    base["event_id"] = "EVT_" + stable_hash(event_identity, 18)
    # Stable per news-company pair identity for lifecycle/audit diagnostics.
    base["tracking_id"] = "TRK_" + stable_hash(
        f"{row.get('news_id','')}|{row.get('security_id','')}|{row.get('yahoo_ticker','')}", 18
    )

    if row.get("stage05_input_status") != "ELIGIBLE":
        base.update({
            "event_status": "DATA_ISSUE",
            "event_day_reached": "NONE",
            "price_data_status": row.get("stage05_input_status"),
            "pre_event_close": np.nan,
            "stock_return_t0": np.nan,
            "market_return_t0": np.nan,
            "abnormal_return_t0": np.nan,
            "car_3d": np.nan,
            "historical_ar_volatility": np.nan,
            "estimation_observations": 0,
            "reaction_threshold_3d": np.nan,
            "reaction_label": "",
        })
        return base, []

    if t0 is None:
        base.update({
            "event_status": "NEW",
            "event_day_reached": "WAITING_T0",
            "price_data_status": alignment,
            "pre_event_close": np.nan,
            "stock_return_t0": np.nan,
            "market_return_t0": np.nan,
            "abnormal_return_t0": np.nan,
            "car_3d": np.nan,
            "historical_ar_volatility": np.nan,
            "estimation_observations": 0,
            "reaction_threshold_3d": np.nan,
            "reaction_label": "",
        })
        return base, []

    if stock_history.empty:
        base.update({
            "event_status": "DATA_ISSUE",
            "event_day_reached": "NONE",
            "price_data_status": "NO_STOCK_PRICE_DATA",
            "pre_event_close": np.nan,
            "stock_return_t0": np.nan,
            "market_return_t0": np.nan,
            "abnormal_return_t0": np.nan,
            "car_3d": np.nan,
            "historical_ar_volatility": np.nan,
            "estimation_observations": 0,
            "reaction_threshold_3d": np.nan,
            "reaction_label": "",
        })
        return base, []

    stock_map = _close_map(stock_history)
    market_map = _close_map(benchmark_history)
    event_dates = [d for d in bench_dates if d >= t0][:config.event_days]
    prior_dates = [d for d in bench_dates if d < t0]
    if not prior_dates:
        pre_date = None
    else:
        pre_date = prior_dates[-1]

    if pre_date is None or pre_date not in stock_map or pre_date not in market_map:
        base.update({
            "event_status": "DATA_ISSUE",
            "event_day_reached": "NONE",
            "price_data_status": "MISSING_PRE_EVENT_PRICE",
            "pre_event_close": np.nan,
            "stock_return_t0": np.nan,
            "market_return_t0": np.nan,
            "abnormal_return_t0": np.nan,
            "car_3d": np.nan,
            "historical_ar_volatility": np.nan,
            "estimation_observations": 0,
            "reaction_threshold_3d": np.nan,
            "reaction_label": "",
        })
        return base, []

    daily_rows: List[dict] = []
    prev_date = pre_date
    prev_stock = safe_float(stock_map.get(pre_date))
    prev_market = safe_float(market_map.get(pre_date))

    for offset, date in enumerate(event_dates):
        stock_close = safe_float(stock_map.get(date))
        market_close = safe_float(market_map.get(date))
        if not np.isfinite(stock_close) or not np.isfinite(market_close):
            # Do not shift forward to a different calendar day; preserve event timing.
            break
        stock_return = _pct_return(stock_close, prev_stock)
        market_return = _pct_return(market_close, prev_market)
        ar = stock_return - market_return if np.isfinite(stock_return) and np.isfinite(market_return) else np.nan
        daily_rows.append({
            "event_id": base["event_id"],
            "news_id": row.get("news_id", ""),
            "security_id": row.get("security_id", ""),
            "yahoo_ticker": row.get("yahoo_ticker", ""),
            "event_day": f"t+{offset}" if offset else "t0",
            "event_day_offset": offset,
            "trading_date": str(date),
            "previous_trading_date": str(prev_date),
            "stock_close": stock_close,
            "market_close": market_close,
            "stock_return": stock_return,
            "market_return": market_return,
            "abnormal_return": ar,
            "calculated_at": now,
        })
        prev_date = date
        prev_stock = stock_close
        prev_market = market_close

    observed = len(daily_rows)
    car = float(np.nansum([r["abnormal_return"] for r in daily_rows])) if observed else np.nan
    sigma, n_est = compute_pre_event_ar_volatility(stock_history, benchmark_history, t0, config)
    threshold = (
        config.threshold_multiplier * sigma * math.sqrt(config.event_days)
        if np.isfinite(sigma) else np.nan
    )

    if observed == 0:
        status, reached, price_status = "NEW", "WAITING_T0", "WAITING_FOR_T0_PRICE"
    elif observed < config.event_days:
        status, reached, price_status = "ACTIVE", daily_rows[-1]["event_day"], "PARTIAL_EVENT_WINDOW"
    elif not np.isfinite(threshold):
        status, reached, price_status = "DATA_ISSUE", daily_rows[-1]["event_day"], "INSUFFICIENT_ESTIMATION_HISTORY"
    else:
        status, reached, price_status = "COMPLETED", daily_rows[-1]["event_day"], "COMPLETE"

    label = ""
    if status == "COMPLETED":
        if car > threshold:
            label = "UP"
        elif car < -threshold:
            label = "DOWN"
        else:
            label = "NEUTRAL"

    first = daily_rows[0] if daily_rows else {}
    base.update({
        "event_status": status,
        "event_day_reached": reached,
        "price_data_status": price_status,
        "pre_event_date": str(pre_date),
        "pre_event_close": prev_stock if False else safe_float(stock_map.get(pre_date)),
        "stock_return_t0": first.get("stock_return", np.nan),
        "market_return_t0": first.get("market_return", np.nan),
        "abnormal_return_t0": first.get("abnormal_return", np.nan),
        "car_3d": car,
        "historical_ar_volatility": sigma,
        "estimation_observations": n_est,
        "reaction_threshold_3d": threshold,
        "reaction_label": label,
    })

    # Friendly display fields for Streamlit; calculations remain in decimal form.
    base["car_3d_pct"] = car * 100 if np.isfinite(car) else np.nan
    base["reaction_threshold_3d_pct"] = threshold * 100 if np.isfinite(threshold) else np.nan
    base["abnormal_return_t0_pct"] = base["abnormal_return_t0"] * 100 if np.isfinite(safe_float(base["abnormal_return_t0"])) else np.nan
    return base, daily_rows


def collapse_same_event_day(events: pd.DataFrame) -> pd.DataFrame:
    """Conservative event de-duplication after t0 is known.

    Same story/group + same security + same aligned event date becomes one market event.
    Different trading-day updates remain separate. When two rows collide, keep the
    most complete price-reaction row and then the earliest publication.
    """
    if events.empty or "event_id" not in events.columns:
        return events
    result = events.copy()
    priority = {"COMPLETED": 4, "ACTIVE": 3, "NEW": 2, "DATA_ISSUE": 1}
    result["_status_priority"] = result["event_status"].map(priority).fillna(0)
    result["_pub_sort"] = pd.to_datetime(
        result.get("published_datetime_kl", pd.Series(index=result.index, dtype=object)),
        errors="coerce", utc=True
    )
    result = (
        result.sort_values(["_status_priority", "_pub_sort"], ascending=[False, True])
        .drop_duplicates("event_id", keep="first")
        .drop(columns=["_status_priority", "_pub_sort"])
    )
    return result.reset_index(drop=True)


# -----------------------------------------------------------------------------
# Persistence, validation, sensitivity analysis
# -----------------------------------------------------------------------------

def _sqlite_safe_df(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for col in result.columns:
        if pd.api.types.is_datetime64_any_dtype(result[col]):
            result[col] = result[col].map(lambda x: None if pd.isna(x) else pd.Timestamp(x).isoformat())
        elif result[col].dtype == "object":
            result[col] = result[col].map(
                lambda x: None if x is None or (isinstance(x, float) and np.isnan(x)) else str(x)
            )
    return result.replace({np.nan: None, pd.NaT: None})


def merge_master(old: pd.DataFrame, new: pd.DataFrame, key: str) -> pd.DataFrame:
    if old.empty:
        return new.copy()
    if new.empty:
        return old.copy()
    combined = pd.concat([old, new], ignore_index=True)
    if key in combined.columns:
        combined = combined.drop_duplicates(subset=[key], keep="last")
    return combined.reset_index(drop=True)


def merge_daily_master(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    if old.empty:
        return new.copy()
    if new.empty:
        return old.copy()
    combined = pd.concat([old, new], ignore_index=True)
    keys = [c for c in ["event_id", "event_day_offset"] if c in combined.columns]
    if keys:
        combined = combined.drop_duplicates(subset=keys, keep="last")
    return combined.reset_index(drop=True)


def _append_quality_flag(current: object, flag: str) -> str:
    existing = [x.strip() for x in clean_text(current).split(";") if x.strip()]
    if flag not in existing:
        existing.append(flag)
    return ";".join(existing)


def apply_event_quality_flags(
    events: pd.DataFrame,
    daily: pd.DataFrame,
    config: PriceReactionConfig,
) -> pd.DataFrame:
    """Attach explicit ground-truth quality gates without discarding events.

    Extreme event-window returns remain a hard review gate. Multiple distinct news
    events for the same security on the same aligned event date share an identical
    daily market-reaction window, so they are marked as a *shared market window*
    rather than all being discarded. Stage 06 can preserve the news-level rows while
    using ``ground_truth_weight = 1 / shared_window_count`` so one stock-day reaction
    does not receive disproportionate training weight.
    """
    if events.empty:
        return events.copy()

    result = events.copy()
    result["reaction_quality_status"] = "NOT_READY"
    result["quality_flags"] = ""
    result["ground_truth_eligible"] = 0
    result["ground_truth_weight"] = 0.0
    result["same_security_event_date_count"] = 0
    result["market_window_key"] = ""

    completed_mask = result["event_status"].eq("COMPLETED")
    result.loc[completed_mask, "reaction_quality_status"] = "OK"
    result.loc[completed_mask, "ground_truth_eligible"] = 1
    result.loc[completed_mask, "ground_truth_weight"] = 1.0

    security_key = result.get("security_id", pd.Series(index=result.index, dtype=object)).map(clean_text)
    ticker_key = result.get("yahoo_ticker", pd.Series(index=result.index, dtype=object)).map(clean_text)
    security_key = security_key.where(security_key.ne(""), ticker_key)
    event_date = result.get("event_date", pd.Series(index=result.index, dtype=object)).map(clean_text)
    event_id = result.get("event_id", pd.Series(index=result.index, dtype=object)).map(clean_text)

    confound_frame = pd.DataFrame({
        "idx": result.index,
        "security_key": security_key,
        "event_date": event_date,
        "event_id": event_id,
        "completed": completed_mask,
    })
    valid = confound_frame[
        confound_frame["completed"]
        & confound_frame["security_key"].ne("")
        & confound_frame["event_date"].ne("")
    ].copy()

    if not valid.empty:
        valid["market_window_key"] = valid["security_key"] + "|" + valid["event_date"]
        valid["window_count"] = valid.groupby(["security_key", "event_date"])["event_id"].transform("nunique")
        idx_to_count = dict(zip(valid["idx"], valid["window_count"]))
        idx_to_key = dict(zip(valid["idx"], valid["market_window_key"]))
        result.loc[valid["idx"], "same_security_event_date_count"] = valid["idx"].map(idx_to_count).astype(int).values
        result.loc[valid["idx"], "market_window_key"] = valid["idx"].map(idx_to_key).values

        shared = valid[valid["window_count"].gt(1)].copy()
        if not shared.empty:
            shared_idx = shared["idx"].tolist()
            result.loc[shared_idx, "reaction_quality_status"] = "CAUTION"
            result.loc[shared_idx, "quality_flags"] = result.loc[shared_idx, "quality_flags"].map(
                lambda x: _append_quality_flag(x, "SHARED_MARKET_REACTION_WINDOW")
            )
            counts = pd.to_numeric(result.loc[shared_idx, "same_security_event_date_count"], errors="coerce")
            result.loc[shared_idx, "ground_truth_weight"] = (1.0 / counts).values
            # Keep eligible: this is a prediction label association, not a causal attribution.
            # Weighting prevents one identical stock-day reaction from being over-counted.

    if not daily.empty and "stock_return" in daily.columns:
        r = pd.to_numeric(daily["stock_return"], errors="coerce")
        extreme_ids = set(
            daily.loc[r.abs() > config.extreme_return_review_threshold, "event_id"].astype(str)
        )
        if extreme_ids:
            mask = result["event_id"].astype(str).isin(extreme_ids)
            result.loc[mask, "reaction_quality_status"] = "REVIEW"
            result.loc[mask, "quality_flags"] = result.loc[mask, "quality_flags"].map(
                lambda x: _append_quality_flag(x, "EXTREME_EVENT_WINDOW_RETURN")
            )
            result.loc[mask, "ground_truth_eligible"] = 0
            result.loc[mask, "ground_truth_weight"] = 0.0

    issue_mask = result["event_status"].eq("DATA_ISSUE")
    result.loc[issue_mask, "reaction_quality_status"] = "DATA_ISSUE"
    result.loc[issue_mask, "ground_truth_eligible"] = 0
    result.loc[issue_mask, "ground_truth_weight"] = 0.0

    pending_mask = result["event_status"].isin(["NEW", "ACTIVE"])
    result.loc[pending_mask, "reaction_quality_status"] = "PENDING"
    result.loc[pending_mask, "ground_truth_eligible"] = 0
    result.loc[pending_mask, "ground_truth_weight"] = 0.0
    return result


def reaction_sensitivity(events: pd.DataFrame, multipliers=(1.0, 1.5, 2.0), event_days=3) -> pd.DataFrame:
    eligible_mask = events["event_status"].eq("COMPLETED")
    if "ground_truth_eligible" in events.columns:
        eligible_mask &= pd.to_numeric(events["ground_truth_eligible"], errors="coerce").fillna(0).eq(1)
    completed = events[
        eligible_mask
        & pd.to_numeric(events["car_3d"], errors="coerce").notna()
        & pd.to_numeric(events["historical_ar_volatility"], errors="coerce").notna()
    ].copy()
    weights = (
        pd.to_numeric(completed.get("ground_truth_weight", 1.0), errors="coerce").fillna(1.0)
        if len(completed) else pd.Series(dtype=float)
    )
    rows = []
    for mult in multipliers:
        labels = []
        for _, r in completed.iterrows():
            car = float(r["car_3d"])
            sigma = float(r["historical_ar_volatility"])
            threshold = mult * sigma * math.sqrt(event_days)
            labels.append("UP" if car > threshold else "DOWN" if car < -threshold else "NEUTRAL")
        label_series = pd.Series(labels, index=completed.index, dtype=object)
        counts = label_series.value_counts().to_dict() if labels else {}
        weighted = {
            lab: float(weights[label_series.eq(lab)].sum()) if labels else 0.0
            for lab in ["UP", "DOWN", "NEUTRAL"]
        }
        rows.append({
            "threshold_multiplier": mult,
            "completed_events": len(labels),
            "effective_market_window_weight": float(weights.sum()) if len(weights) else 0.0,
            "UP": int(counts.get("UP", 0)),
            "DOWN": int(counts.get("DOWN", 0)),
            "NEUTRAL": int(counts.get("NEUTRAL", 0)),
            "weighted_UP": weighted["UP"],
            "weighted_DOWN": weighted["DOWN"],
            "weighted_NEUTRAL": weighted["NEUTRAL"],
        })
    return pd.DataFrame(rows)


def validate_stage05(events: pd.DataFrame, daily: pd.DataFrame, config: PriceReactionConfig) -> dict:
    errors: List[str] = []
    warnings: List[str] = []

    if events.empty:
        errors.append("No Stage-05 events were produced.")
    if not events.empty and events["event_id"].astype(str).duplicated().any():
        errors.append("Duplicate event_id rows remain after event de-duplication.")

    if not daily.empty:
        daily_keys = [c for c in ["event_id", "event_day_offset"] if c in daily.columns]
        if len(daily_keys) == 2 and daily.duplicated(daily_keys).any():
            errors.append("Duplicate event_id + event_day_offset rows remain in daily output.")

    completed = events[events["event_status"].eq("COMPLETED")].copy() if not events.empty else pd.DataFrame()
    if not completed.empty:
        bad_labels = completed[~completed["reaction_label"].isin(["UP", "DOWN", "NEUTRAL"])]
        if len(bad_labels):
            errors.append(f"{len(bad_labels)} completed events have no valid reaction label.")
        bad_obs = completed[pd.to_numeric(completed["estimation_observations"], errors="coerce") < config.min_estimation_observations]
        if len(bad_obs):
            errors.append(f"{len(bad_obs)} completed events have too few estimation observations.")

        if not daily.empty:
            counts = daily.groupby("event_id")["event_day_offset"].nunique()
            incomplete = [eid for eid in completed["event_id"].astype(str) if int(counts.get(eid, 0)) != config.event_days]
            if incomplete:
                errors.append(f"{len(incomplete)} completed events do not have exactly {config.event_days} unique daily rows.")

            daily_car = daily.groupby("event_id")["abnormal_return"].sum(min_count=1)
            mismatched = []
            for _, r in completed.iterrows():
                eid = str(r["event_id"])
                reported = safe_float(r.get("car_3d"))
                recomputed = safe_float(daily_car.get(eid))
                if np.isfinite(reported) and np.isfinite(recomputed) and abs(reported - recomputed) > 1e-10:
                    mismatched.append(eid)
            if mismatched:
                errors.append(f"{len(mismatched)} completed-event CAR values do not equal the sum of daily abnormal returns.")

        threshold = pd.to_numeric(completed["reaction_threshold_3d"], errors="coerce")
        if (threshold <= 0).any():
            errors.append("One or more completed events have a non-positive reaction threshold.")

    eligible_count = 0
    review_count = 0
    shared_count = 0
    effective_weight = 0.0
    if "ground_truth_eligible" in events.columns:
        eligible_mask = pd.to_numeric(events["ground_truth_eligible"], errors="coerce").fillna(0).eq(1)
        eligible_count = int(eligible_mask.sum())
        if "ground_truth_weight" in events.columns:
            effective_weight = float(
                pd.to_numeric(events.loc[eligible_mask, "ground_truth_weight"], errors="coerce").fillna(0).sum()
            )
    if "reaction_quality_status" in events.columns:
        review_count = int(events["reaction_quality_status"].eq("REVIEW").sum())
        if review_count:
            warnings.append(
                f"{review_count} completed event(s) were excluded from Stage-06 ground truth pending quality review."
            )
    if "quality_flags" in events.columns:
        shared_count = int(
            events["quality_flags"].astype(str).str.contains("SHARED_MARKET_REACTION_WINDOW", regex=False).sum()
        )
        if shared_count:
            warnings.append(
                f"{shared_count} completed event(s) share a security + event date with another distinct news event. "
                "They remain eligible, but Stage 06 should use ground_truth_weight so each shared stock-day reaction "
                "has total weight approximately 1."
            )

    if not daily.empty:
        extreme = daily[pd.to_numeric(daily["stock_return"], errors="coerce").abs() > config.extreme_return_review_threshold]
        if len(extreme):
            warnings.append(
                f"{len(extreme)} daily stock returns exceed ±{config.extreme_return_review_threshold:.0%}; "
                "affected events are quality-gated for review."
            )

    status_counts = events["event_status"].value_counts(dropna=False).to_dict() if not events.empty else {}
    label_counts = completed["reaction_label"].value_counts(dropna=False).to_dict() if not completed.empty else {}
    issue_counts = (
        events.loc[events["event_status"].eq("DATA_ISSUE"), "price_data_status"].value_counts(dropna=False).to_dict()
        if not events.empty and "price_data_status" in events.columns else {}
    )
    alignment_counts = (
        events["event_alignment"].value_counts(dropna=False).to_dict()
        if not events.empty and "event_alignment" in events.columns else {}
    )
    return {
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "event_status_counts": status_counts,
        "completed_label_counts": label_counts,
        "data_issue_counts": issue_counts,
        "event_alignment_counts": alignment_counts,
        "total_events": int(len(events)),
        "completed_events": int(len(completed)),
        "ground_truth_eligible_events": eligible_count,
        "effective_ground_truth_weight": effective_weight,
        "quality_review_events": review_count,
        "shared_market_window_events": shared_count,
    }

def persist_outputs(
    events: pd.DataFrame,
    daily: pd.DataFrame,
    input_audit: pd.DataFrame,
    meta: dict,
    config: PriceReactionConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    existing_master = safe_read_csv(config.master_output_path) if config.master_output_path.exists() else pd.DataFrame()
    existing_daily = safe_read_csv(config.master_daily_path) if config.master_daily_path.exists() else pd.DataFrame()
    master = merge_master(existing_master, events, "event_id")
    daily_master = merge_daily_master(existing_daily, daily)

    events.to_csv(config.latest_output_path, index=False)
    daily.to_csv(config.latest_daily_path, index=False)
    master.to_csv(config.master_output_path, index=False)
    daily_master.to_csv(config.master_daily_path, index=False)

    if config.save_root_compatibility_csv:
        events.to_csv(config.root() / "news_price_linkage.csv", index=False)

    config.schema_path.write_text(json.dumps({
        "schema_version": SCHEMA_VERSION,
        "updated_at": utc_string(),
        "description": "Stage 05 historical price reaction / event-study schema",
        "baseline": {
            "benchmark_ticker": config.benchmark_ticker,
            "estimation_days": config.estimation_days,
            "pre_event_gap_days": config.pre_event_gap_days,
            "event_days": config.event_days,
            "threshold_multiplier": config.threshold_multiplier,
            "abnormal_return_model": "market_adjusted",
            "market_open_time": f"{config.market_open_hour:02d}:{config.market_open_minute:02d}",
            "market_close_time": f"{config.market_close_hour:02d}:{config.market_close_minute:02d}",
            "shared_market_window_weighting": "1 / same_security_event_date_count",
            "extreme_return_review_threshold": config.extreme_return_review_threshold,
        },
    }, indent=2), encoding="utf-8")

    if config.save_database:
        with sqlite3.connect(config.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            _sqlite_safe_df(events).to_sql("news_price_reaction", conn, if_exists="replace", index=False)
            _sqlite_safe_df(master).to_sql("news_price_reaction_master", conn, if_exists="replace", index=False)
            _sqlite_safe_df(daily).to_sql("price_reaction_daily", conn, if_exists="replace", index=False)
            _sqlite_safe_df(daily_master).to_sql("price_reaction_daily_master", conn, if_exists="replace", index=False)
            _sqlite_safe_df(events).to_sql("news_price_linkage", conn, if_exists="replace", index=False)
            _sqlite_safe_df(input_audit).to_sql("price_reaction_input_audit", conn, if_exists="replace", index=False)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS price_reaction_runs (
                    price_reaction_run_id TEXT PRIMARY KEY,
                    schema_version TEXT,
                    started_at TEXT,
                    completed_at TEXT,
                    stage04_source TEXT,
                    input_rows INTEGER,
                    eligible_rows INTEGER,
                    output_events INTEGER,
                    completed_events INTEGER,
                    validation_json TEXT,
                    download_json TEXT
                )
            """)
            conn.execute(
                "INSERT OR REPLACE INTO price_reaction_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    meta["price_reaction_run_id"], SCHEMA_VERSION, meta["started_at"], meta["completed_at"],
                    meta["stage04_source"], meta["input_rows"], meta["eligible_rows"],
                    meta["output_events"], meta["completed_events"],
                    json.dumps(meta["validation"], ensure_ascii=False),
                    json.dumps(meta["download"], ensure_ascii=False),
                ),
            )
    return master, daily_master


# -----------------------------------------------------------------------------
# Main pipeline
# -----------------------------------------------------------------------------

def run_price_reaction(config: Optional[PriceReactionConfig] = None) -> Dict[str, object]:
    config = config or PriceReactionConfig()
    ensure_directories(config)
    run_id = f"PRICERUN_{datetime.now(KL_TZ).strftime('%Y%m%d_%H%M%S')}"
    started_at = utc_string()

    with ExclusiveLock(config.lock_path, config.lock_timeout_seconds):
        raw, stage04_source = discover_stage04_input(config)
        input_audit = normalize_stage04(raw)
        eligible = input_audit[input_audit["stage05_input_status"].eq("ELIGIBLE")].copy()

        price_cache, download_meta = build_price_cache(input_audit, config)
        benchmark = price_cache.get(config.benchmark_ticker, pd.DataFrame())
        if benchmark.empty and not eligible.empty:
            raise RuntimeError(
                f"Benchmark {config.benchmark_ticker} price data could not be downloaded; "
                "Stage 05 cannot compute abnormal returns safely."
            )

        event_rows: List[dict] = []
        daily_rows: List[dict] = []
        # Exact duplicates remain in input_audit for traceability but are not independent market events.
        analysis_input = input_audit[~input_audit["stage05_input_status"].eq("EXACT_DUPLICATE_SKIPPED")].copy()
        for i, (_, row) in enumerate(analysis_input.iterrows(), 1):
            ticker = row.get("yahoo_ticker", "")
            stock_hist = price_cache.get(ticker, pd.DataFrame())
            event, daily = analyze_event(row, stock_hist, benchmark, config)
            event_rows.append(event)
            daily_rows.extend(daily)
            if i % 25 == 0 or i == len(analysis_input):
                print(f"Analyzed {i}/{len(analysis_input)} Stage-04 pairs")

        raw_event_count = len(event_rows)
        events = collapse_same_event_day(pd.DataFrame(event_rows))
        collapsed_event_rows = raw_event_count - len(events)

        daily = pd.DataFrame(daily_rows)
        daily_duplicate_rows_removed = 0
        if not daily.empty and not events.empty:
            # Keep daily rows only for the exact news row chosen by event collapse, then
            # enforce one row per event/day. Without this, same-story same-day coverage
            # could leave duplicate t0/t+1/t+2 rows in Streamlit/SQLite.
            keepers = events[["event_id", "news_id"]].drop_duplicates()
            daily = daily.merge(keepers, on=["event_id", "news_id"], how="inner")
            before = len(daily)
            daily = (
                daily.sort_values(["event_id", "event_day_offset", "calculated_at"])
                .drop_duplicates(["event_id", "event_day_offset"], keep="last")
                .reset_index(drop=True)
            )
            daily_duplicate_rows_removed = before - len(daily)

        events = apply_event_quality_flags(events, daily, config)
        validation = validate_stage05(events, daily, config)
        completed_at = utc_string()
        meta = {
            "price_reaction_run_id": run_id,
            "schema_version": SCHEMA_VERSION,
            "started_at": started_at,
            "completed_at": completed_at,
            "stage04_source": stage04_source,
            "input_rows": int(len(input_audit)),
            "eligible_rows": int(len(eligible)),
            "output_events": int(len(events)),
            "completed_events": int((events["event_status"] == "COMPLETED").sum()) if not events.empty else 0,
            "ground_truth_eligible_events": int(pd.to_numeric(events.get("ground_truth_eligible", 0), errors="coerce").fillna(0).eq(1).sum()) if not events.empty else 0,
            "collapsed_same_event_day_rows": int(collapsed_event_rows),
            "daily_duplicate_rows_removed": int(daily_duplicate_rows_removed),
            "validation": validation,
            "download": download_meta,
        }

        master, daily_master = persist_outputs(events, daily, input_audit, meta, config)
        sensitivity = reaction_sensitivity(events, event_days=config.event_days)

        return {
            "events": events,
            "daily": daily,
            "master": master,
            "daily_master": daily_master,
            "input_audit": input_audit,
            "sensitivity": sensitivity,
            "meta": meta,
            "config": config,
        }


if __name__ == "__main__":
    result = run_price_reaction()
    print(json.dumps(result["meta"], indent=2, default=str))
    print("\nSensitivity check:")
    print(result["sensitivity"].to_string(index=False))
