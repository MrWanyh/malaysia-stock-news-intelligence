from __future__ import annotations

"""
Stage 05 Daily Fast + Cached v2
===============================

Production wrapper around the frozen price_reaction_pipeline_v1_4.py.

This file changes execution efficiency only:
- only new Stage-04 pairs and existing NEW/ACTIVE Stage-05 events are re-evaluated;
- COMPLETED historical events are preserved;
- yfinance price history is persisted under data/cache/price_history_v1_4;
- missing/stale tickers are downloaded in bulk batches instead of one HTTP request per ticker;
- cached history is merged/deduplicated by trading date;
- the original Stage-05 v1.4 event-study calculations, threshold (1.5), t0/t+1/t+2 window,
  market-adjusted AR/CAR logic, quality gates, and persistence remain unchanged.

No Stage-06 model training/tuning occurs here.
"""

import argparse
import json
import os
import re
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import price_reaction_pipeline_v1_4 as base


PAIR_COLS = ["news_id", "security_id", "yahoo_ticker"]
PENDING_STATUSES = {"NEW", "ACTIVE"}
CACHE_DIRNAME = "price_history_v1_4"



def _stage05_lock_pid(lock_path: Path):
    """Read the PID written by price_reaction_pipeline_v1_4.ExclusiveLock."""
    try:
        raw = lock_path.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"\bpid=(\d+)\b", raw)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def _pid_is_running(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        if os.name == "nt":
            import subprocess
            r = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            out = (r.stdout or "").strip()
            return (
                r.returncode == 0
                and bool(out)
                and "No tasks are running" not in out
                and f'"{pid}"' in out
            )
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def _repair_dead_stage05_lock(lock_path: Path) -> bool:
    """
    Remove a Stage05 lock only when the PID recorded inside it is no longer alive.
    Return True when no active Stage05 lock remains.
    """
    if not lock_path.exists():
        return True

    pid = _stage05_lock_pid(lock_path)
    if pid and _pid_is_running(pid):
        print(f"Stage05 lock is active (PID {pid}); refusing to overlap another run.", flush=True)
        return False

    if pid:
        try:
            lock_path.unlink(missing_ok=True)
            print(f"Removed stale Stage05 lock from dead PID {pid}.", flush=True)
            return True
        except Exception as exc:
            print(f"Could not remove stale Stage05 lock: {exc}", flush=True)
            return False

    # No PID means the lock cannot be proven stale safely.
    return False


def clean_str(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value).strip()


def pair_keys(df: pd.DataFrame) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=str)
    x = df.copy()
    for col in PAIR_COLS:
        if col not in x.columns:
            x[col] = ""
    return (
        x["news_id"].map(clean_str)
        + "||"
        + x["security_id"].map(clean_str)
        + "||"
        + x["yahoo_ticker"].map(clean_str)
    )


def read_previous_input_audit(db_path: Path) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(db_path) as conn:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='price_reaction_input_audit'"
            ).fetchone()
            if not exists:
                return pd.DataFrame()
            return pd.read_sql_query(
                "SELECT news_id, security_id, yahoo_ticker, stage05_input_status "
                "FROM price_reaction_input_audit",
                conn,
            )
    except Exception:
        return pd.DataFrame()


def choose_actionable_rows(
    full_input: pd.DataFrame,
    existing_master: pd.DataFrame,
    previous_input_audit: pd.DataFrame,
    retry_data_issues: bool = False,
) -> tuple[pd.DataFrame, dict]:
    full = full_input.copy()
    full["_pair_key_fast"] = pair_keys(full)

    if not previous_input_audit.empty:
        seen_keys = set(pair_keys(previous_input_audit))
        seen_source = "price_reaction_input_audit"
    elif not existing_master.empty:
        seen_keys = set(pair_keys(existing_master))
        seen_source = "news_price_reaction_master fallback"
    else:
        seen_keys = set()
        seen_source = "none"

    new_mask = ~full["_pair_key_fast"].isin(seen_keys)
    pending_keys: set[str] = set()
    retry_issue_keys: set[str] = set()

    if not existing_master.empty:
        master = existing_master.copy()
        master["_pair_key_fast"] = pair_keys(master)
        if "event_status" in master.columns:
            status = master["event_status"].fillna("").astype(str).str.upper()
            pending_keys = set(master.loc[status.isin(PENDING_STATUSES), "_pair_key_fast"])

            if retry_data_issues:
                price_status = (
                    master["price_data_status"].fillna("").astype(str).str.upper()
                    if "price_data_status" in master.columns
                    else pd.Series("", index=master.index)
                )
                retryable = status.eq("DATA_ISSUE") & price_status.isin(
                    {"NO_STOCK_PRICE_DATA", "MISSING_PRE_EVENT_PRICE"}
                )
                retry_issue_keys = set(master.loc[retryable, "_pair_key_fast"])

    pending_mask = full["_pair_key_fast"].isin(pending_keys)
    retry_mask = full["_pair_key_fast"].isin(retry_issue_keys)
    action_mask = new_mask | pending_mask | retry_mask
    action = full.loc[action_mask].copy().drop(columns=["_pair_key_fast"])

    return action.reset_index(drop=True), {
        "seen_key_source": seen_source,
        "full_stage04_rows": int(len(full)),
        "new_stage04_pairs": int(new_mask.sum()),
        "pending_stage05_pairs": int(pending_mask.sum()),
        "retry_data_issue_pairs": int(retry_mask.sum()),
        "actionable_rows": int(action_mask.sum()),
    }


def cache_filename(ticker: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", ticker.strip())
    return (safe or "UNKNOWN") + ".csv"


def cache_path(config: base.PriceReactionConfig, ticker: str) -> Path:
    return config.data_dir / "cache" / CACHE_DIRNAME / cache_filename(ticker)


def load_cached_history(config: base.PriceReactionConfig, ticker: str) -> pd.DataFrame:
    path = cache_path(config, ticker)
    if not path.exists():
        return pd.DataFrame(columns=["date", "close"])
    try:
        x = pd.read_csv(path)
        if "date" not in x.columns or "close" not in x.columns:
            return pd.DataFrame(columns=["date", "close"])
        x["date"] = pd.to_datetime(x["date"], errors="coerce").dt.date
        x["close"] = pd.to_numeric(x["close"], errors="coerce")
        return (
            x.dropna(subset=["date", "close"])
            .drop_duplicates("date", keep="last")
            .sort_values("date")[["date", "close"]]
            .reset_index(drop=True)
        )
    except Exception:
        return pd.DataFrame(columns=["date", "close"])


def save_cached_history(config: base.PriceReactionConfig, ticker: str, hist: pd.DataFrame) -> None:
    if hist is None or hist.empty:
        return
    path = cache_path(config, ticker)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = hist.copy()
    x["date"] = pd.to_datetime(x["date"], errors="coerce").dt.date
    x["close"] = pd.to_numeric(x["close"], errors="coerce")
    x = (
        x.dropna(subset=["date", "close"])
        .drop_duplicates("date", keep="last")
        .sort_values("date")[["date", "close"]]
        .reset_index(drop=True)
    )
    tmp = path.with_suffix(".tmp")
    x.to_csv(tmp, index=False)
    os.replace(tmp, path)


def merge_history(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    parts = [x for x in (old, new) if x is not None and not x.empty]
    if not parts:
        return pd.DataFrame(columns=["date", "close"])
    x = pd.concat(parts, ignore_index=True)
    x["date"] = pd.to_datetime(x["date"], errors="coerce").dt.date
    x["close"] = pd.to_numeric(x["close"], errors="coerce")
    return (
        x.dropna(subset=["date", "close"])
        .drop_duplicates("date", keep="last")
        .sort_values("date")[["date", "close"]]
        .reset_index(drop=True)
    )


def cache_is_fresh(path: Path, ttl_hours: float) -> bool:
    if not path.exists():
        return False
    try:
        return (time.time() - path.stat().st_mtime) < ttl_hours * 3600
    except Exception:
        return False


def bulk_download(
    tickers: list[str],
    start_date,
    end_date,
    config: base.PriceReactionConfig,
    batch_size: int,
) -> tuple[dict[str, pd.DataFrame], int]:
    """Download many tickers with yfinance in a few bulk calls."""
    if not tickers:
        return {}, 0
    if base.yf is None:
        raise ImportError("Stage 05 requires yfinance.")

    out: dict[str, pd.DataFrame] = {}
    requests = 0
    for offset in range(0, len(tickers), batch_size):
        batch = tickers[offset : offset + batch_size]
        label = f"{offset + 1}-{min(offset + len(batch), len(tickers))}/{len(tickers)}"
        print(f"Bulk price download {label} ({len(batch)} tickers)", flush=True)
        try:
            raw = base.yf.download(
                batch if len(batch) > 1 else batch[0],
                start=str(start_date),
                end=str(end_date),
                interval="1d",
                auto_adjust=True,
                repair=True,
                actions=False,
                progress=False,
                threads=True,
                timeout=30,
                multi_level_index=True,
            )
            requests += 1
            for ticker in batch:
                try:
                    out[ticker] = base._normalize_history_columns(raw, ticker)
                except Exception:
                    out[ticker] = pd.DataFrame(columns=["date", "close"])
        except Exception as exc:
            requests += 1
            print(f"[WARN] Bulk download failed for {len(batch)} tickers: {exc}", flush=True)
            for ticker in batch:
                out[ticker] = pd.DataFrame(columns=["date", "close"])
        time.sleep(config.request_pause_seconds)
    return out, requests


def build_cached_price_cache(
    events: pd.DataFrame,
    config: base.PriceReactionConfig,
    ttl_hours: float = 8.0,
    bulk_batch_size: int = 40,
    force_refresh: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict]:
    eligible = events[events["stage05_input_status"].eq("ELIGIBLE")].copy()
    if eligible.empty:
        return {}, {
            "downloaded": 0,
            "failed": 0,
            "tickers": [],
            "cache_hits": 0,
            "remote_tickers": 0,
            "bulk_requests": 0,
        }

    min_pub = eligible["published_datetime_kl"].min()
    max_pub = eligible["published_datetime_kl"].max()
    start_date = min_pub.date() - timedelta(days=config.history_calendar_buffer_days)
    today_kl = datetime.now(base.KL_TZ).date()
    desired_end = max(max_pub.date(), today_kl) + timedelta(days=config.future_calendar_buffer_days)
    end_date = desired_end + timedelta(days=1)  # yfinance end is exclusive

    tickers = sorted(set(eligible["yahoo_ticker"].dropna().astype(str)))
    if config.benchmark_ticker not in tickers:
        tickers.append(config.benchmark_ticker)

    cached: dict[str, pd.DataFrame] = {}
    full_refresh: list[str] = []
    tail_refresh: list[str] = []
    hit_count = 0

    for ticker in tickers:
        hist = load_cached_history(config, ticker)
        cached[ticker] = hist
        path = cache_path(config, ticker)

        if hist.empty:
            full_refresh.append(ticker)
            continue

        min_cached = min(hist["date"])
        if min_cached > start_date:
            # Rare case: a newly actionable event needs more historical context
            # than the ticker cache currently contains.
            full_refresh.append(ticker)
            continue

        if force_refresh or not cache_is_fresh(path, ttl_hours):
            tail_refresh.append(ticker)
        else:
            hit_count += 1

    bulk_requests = 0
    remote_tickers: set[str] = set()

    # Full-history cache misses are still batched, so the first cached run does not
    # fall back to one yfinance request per ticker.
    if full_refresh:
        full_data, reqs = bulk_download(
            full_refresh, start_date, end_date, config, bulk_batch_size
        )
        bulk_requests += reqs
        remote_tickers.update(full_refresh)
        for ticker in full_refresh:
            merged = merge_history(cached.get(ticker), full_data.get(ticker))
            cached[ticker] = merged
            save_cached_history(config, ticker, merged)

    # Existing caches only need a short overlapping tail update. The overlap protects
    # against corrected daily closes while avoiding repeated 150+ day downloads.
    if tail_refresh:
        tail_start = max(start_date, today_kl - timedelta(days=14))
        tail_data, reqs = bulk_download(
            tail_refresh, tail_start, end_date, config, bulk_batch_size
        )
        bulk_requests += reqs
        remote_tickers.update(tail_refresh)
        for ticker in tail_refresh:
            merged = merge_history(cached.get(ticker), tail_data.get(ticker))
            cached[ticker] = merged
            save_cached_history(config, ticker, merged)

    # Retry only tickers that remain empty after bulk mode. This retains the original
    # per-ticker retry behaviour as a fallback rather than the normal path.
    individual_retries = 0
    for ticker in tickers:
        if cached.get(ticker, pd.DataFrame()).empty:
            individual_retries += 1
            hist = base.download_history(ticker, start_date, end_date, config)
            if not hist.empty:
                cached[ticker] = hist
                save_cached_history(config, ticker, hist)

    failed = [t for t in tickers if cached.get(t, pd.DataFrame()).empty]
    downloaded_ok = len(tickers) - len(failed)

    return cached, {
        # Keep compatibility with Stage-05 metadata while making the meaning explicit.
        "downloaded": downloaded_ok,
        "failed": len(failed),
        "failed_tickers": failed,
        "tickers": tickers,
        "start_date": str(start_date),
        "end_date_exclusive": str(end_date),
        "price_cache_dir": str(config.data_dir / "cache" / CACHE_DIRNAME),
        "cache_hits": hit_count,
        "remote_tickers": len(remote_tickers),
        "bulk_requests": bulk_requests,
        "individual_retries": individual_retries,
        "cache_ttl_hours": ttl_hours,
    }


def prepare_incremental_results(
    action_input: pd.DataFrame,
    config: base.PriceReactionConfig,
    ttl_hours: float,
    bulk_batch_size: int,
    force_price_refresh: bool,
):
    eligible = action_input[action_input["stage05_input_status"].eq("ELIGIBLE")].copy()

    price_cache, download_meta = build_cached_price_cache(
        action_input,
        config,
        ttl_hours=ttl_hours,
        bulk_batch_size=bulk_batch_size,
        force_refresh=force_price_refresh,
    )
    benchmark = price_cache.get(config.benchmark_ticker, pd.DataFrame())

    if benchmark.empty and not eligible.empty:
        raise RuntimeError(
            f"Benchmark {config.benchmark_ticker} price data is unavailable; "
            "Stage 05 cannot compute abnormal returns safely."
        )

    event_rows = []
    daily_rows = []
    analysis_input = action_input[
        ~action_input["stage05_input_status"].eq("EXACT_DUPLICATE_SKIPPED")
    ].copy()

    for i, (_, row) in enumerate(analysis_input.iterrows(), 1):
        ticker = clean_str(row.get("yahoo_ticker", ""))
        stock_hist = price_cache.get(ticker, pd.DataFrame())
        event, daily = base.analyze_event(row, stock_hist, benchmark, config)
        event_rows.append(event)
        daily_rows.extend(daily)
        if i % 25 == 0 or i == len(analysis_input):
            print(f"Analyzed {i}/{len(analysis_input)} actionable Stage-04 pairs", flush=True)

    raw_event_count = len(event_rows)
    partial_events = (
        base.collapse_same_event_day(pd.DataFrame(event_rows))
        if event_rows
        else pd.DataFrame()
    )
    collapsed_rows = raw_event_count - len(partial_events)

    partial_daily = pd.DataFrame(daily_rows)
    daily_duplicate_rows_removed = 0
    if not partial_daily.empty and not partial_events.empty:
        keepers = partial_events[["event_id", "news_id"]].drop_duplicates()
        partial_daily = partial_daily.merge(keepers, on=["event_id", "news_id"], how="inner")
        before = len(partial_daily)
        partial_daily = (
            partial_daily
            .sort_values(["event_id", "event_day_offset", "calculated_at"])
            .drop_duplicates(["event_id", "event_day_offset"], keep="last")
            .reset_index(drop=True)
        )
        daily_duplicate_rows_removed = before - len(partial_daily)

    return partial_events, partial_daily, download_meta, collapsed_rows, daily_duplicate_rows_removed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fast cached incremental Stage 05 using frozen v1.4 methodology."
    )
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--retry-data-issues", action="store_true")
    parser.add_argument("--cache-ttl-hours", type=float, default=8.0)
    parser.add_argument("--bulk-batch-size", type=int, default=40)
    parser.add_argument("--force-price-refresh", action="store_true")
    args = parser.parse_args()

    config = base.PriceReactionConfig(project_root=Path(args.project_root).resolve())
    base.ensure_directories(config)

    run_id = f"PRICEFASTCACHED_{datetime.now(base.KL_TZ).strftime('%Y%m%d_%H%M%S')}"
    started_at = base.utc_string()

    print("=" * 84)
    print("STAGE 05 - FAST CACHED INCREMENTAL MARKET REACTION v2")
    print("=" * 84)
    print("Methodology      : price_reaction_pipeline_v1_4 (UNCHANGED)")
    print("Historical mode  : preserve COMPLETED events")
    print("Refresh mode     : new pairs + NEW/ACTIVE lifecycle events")
    print("Price retrieval  : persistent cache + bulk yfinance updates")
    print("=" * 84, flush=True)

    # The frozen v1.4 lock only expires by age. A force-closed/interrupted run can
    # therefore leave a young stale lock behind. Repair only when its recorded PID
    # is demonstrably dead; never remove a lock owned by a live process.
    if config.lock_path.exists() and not _repair_dead_stage05_lock(config.lock_path):
        raise RuntimeError(
            f"Stage 05 lock is still active or cannot be validated safely: {config.lock_path}"
        )

    with base.ExclusiveLock(config.lock_path, config.lock_timeout_seconds):
        raw, stage04_source = base.discover_stage04_input(config)
        full_input = base.normalize_stage04(raw)

        existing_master = (
            base.safe_read_csv(config.master_output_path)
            if config.master_output_path.exists()
            else pd.DataFrame()
        )
        existing_daily = (
            base.safe_read_csv(config.master_daily_path)
            if config.master_daily_path.exists()
            else pd.DataFrame()
        )
        previous_input_audit = read_previous_input_audit(config.db_path)

        action_input, action_meta = choose_actionable_rows(
            full_input,
            existing_master,
            previous_input_audit,
            retry_data_issues=args.retry_data_issues,
        )
        eligible_full = full_input[full_input["stage05_input_status"].eq("ELIGIBLE")].copy()

        print(f"Full Stage04 input       : {len(full_input)}")
        print(f"Existing Stage05 master  : {len(existing_master)}")
        print(f"New Stage04 pairs        : {action_meta['new_stage04_pairs']}")
        print(f"Pending NEW/ACTIVE pairs : {action_meta['pending_stage05_pairs']}")
        print(f"Actionable rows          : {len(action_input)}")

        if action_input.empty:
            print("No Stage05 rows require re-evaluation.")
            print("Existing market-reaction state is already up to date.")
            return 0

        unique_action_tickers = sorted({
            clean_str(x)
            for x in action_input.loc[
                action_input["stage05_input_status"].eq("ELIGIBLE"), "yahoo_ticker"
            ].tolist()
            if clean_str(x)
        })
        print(
            f"Price tickers required   : {len(unique_action_tickers)} + benchmark {config.benchmark_ticker}"
        )
        print("-" * 84, flush=True)

        partial_events, partial_daily, download_meta, collapsed_rows, daily_dup_removed = (
            prepare_incremental_results(
                action_input,
                config,
                ttl_hours=max(0.0, args.cache_ttl_hours),
                bulk_batch_size=max(1, args.bulk_batch_size),
                force_price_refresh=args.force_price_refresh,
            )
        )

        merged_events = base.merge_master(existing_master, partial_events, "event_id")
        merged_daily = base.merge_daily_master(existing_daily, partial_daily)
        merged_events = base.apply_event_quality_flags(merged_events, merged_daily, config)

        validation = base.validate_stage05(merged_events, merged_daily, config)
        if not validation.get("passed", False):
            raise RuntimeError(
                "Fast cached Stage05 global validation failed: "
                + "; ".join(map(str, validation.get("errors", [])))
            )

        completed_at = base.utc_string()
        meta = {
            "price_reaction_run_id": run_id,
            "schema_version": base.SCHEMA_VERSION,
            "started_at": started_at,
            "completed_at": completed_at,
            "stage04_source": stage04_source,
            "input_rows": int(len(full_input)),
            "eligible_rows": int(len(eligible_full)),
            "output_events": int(len(merged_events)),
            "completed_events": int((merged_events["event_status"] == "COMPLETED").sum()) if not merged_events.empty else 0,
            "ground_truth_eligible_events": int(
                pd.to_numeric(merged_events.get("ground_truth_eligible", 0), errors="coerce")
                .fillna(0).eq(1).sum()
            ) if not merged_events.empty else 0,
            "collapsed_same_event_day_rows": int(collapsed_rows),
            "daily_duplicate_rows_removed": int(daily_dup_removed),
            "validation": validation,
            "download": download_meta,
            "incremental_fast_mode": True,
            "persistent_price_cache": True,
            "actionable": action_meta,
        }

        base.persist_outputs(merged_events, merged_daily, full_input, meta, config)

    print("=" * 84)
    print("STAGE 05 FAST CACHED INCREMENTAL COMPLETED")
    print("=" * 84)
    print(f"Actionable rows       : {len(action_input)}")
    print(f"Price cache hits      : {download_meta.get('cache_hits', 0)}")
    print(f"Remote tickers        : {download_meta.get('remote_tickers', 0)}")
    print(f"Bulk HTTP requests    : {download_meta.get('bulk_requests', 0)}")
    print(f"Individual retries    : {download_meta.get('individual_retries', 0)}")
    print(f"Failed tickers        : {download_meta.get('failed', 0)}")
    print(f"Current events        : {len(merged_events)}")
    print(f"Completed events      : {meta['completed_events']}")
    print(f"Ground-truth eligible : {meta['ground_truth_eligible_events']}")
    print(f"Validation passed     : {validation.get('passed', False)}")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
