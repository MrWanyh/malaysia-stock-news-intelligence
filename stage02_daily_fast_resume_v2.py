from __future__ import annotations

"""
Stage 02 Daily Fast/Resumable Wrapper v2
---------------------------------------
Performance-focused wrapper around the frozen news_grouping_pipeline_v3.py.

What it changes:
- NEVER rebuilds historical groups.
- Processes only news_id values not already in grouped_news_master.csv.
- Commits in batches so an interrupted run resumes from remaining articles.
- Replaces candidate preselection with an equivalent but faster implementation:
  * vectorised date-window filtering;
  * market-summary filtering before expensive token work;
  * company entity prefilter before shared-keyword work when entity candidates exist;
  * cached token sets for repeated historical group text/entity calculations.

What it does NOT change:
- candidate windows;
- max_candidate_groups;
- Exact Duplicate / Same Story / Update News rules;
- thresholds;
- relation priority;
- primary-article selection logic.
"""

import argparse
import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import pandas as pd

import news_grouping_pipeline_v3 as base


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


@lru_cache(maxsize=200_000)
def _cached_tokens_from_normalized(norm: str):
    return frozenset(
        w for w in norm.split()
        if len(w) > 2 and w not in base.STOP_WORDS
    )


def cached_token_set(text: object):
    """Equivalent to base.token_set(), but caches repeated historical strings."""
    norm = base.normalize_text(text)
    return _cached_tokens_from_normalized(norm)


def fast_candidate_groups(
    row: pd.Series,
    summary: pd.DataFrame,
    config: base.GroupingConfig,
) -> pd.DataFrame:
    """
    Semantics-preserving replacement for base.candidate_groups().

    The returned candidate set and sort keys follow the original rules.
    Expensive token calculations are delayed until after logically mandatory
    filters whenever doing so cannot change the original result.
    """
    if summary.empty:
        return summary

    c = summary.copy()
    a_type = str(row.get("article_type", "general_business"))

    if a_type == "market_summary":
        limit = config.candidate_days_market
    elif a_type == "company_event":
        limit = config.candidate_days_company
    else:
        limit = config.candidate_days_general

    row_dt = base.parse_datetime(row.get("published_datetime", ""))
    last_dt = pd.to_datetime(c["last_updated_at"], utc=True, errors="coerce")

    if pd.isna(row_dt):
        c["_days"] = 999.0
    else:
        c["_days"] = (
            (last_dt - row_dt)
            .abs()
            .dt.total_seconds()
            .div(86400.0)
            .fillna(999.0)
        )

    c = c[c["_days"] <= limit].copy()
    if c.empty:
        return c

    # Original logic ultimately discards non-market groups for market summaries.
    # Do that before token work.
    if a_type == "market_summary":
        c = c[c["group_type"].astype(str).eq("market_summary")].copy()
        if c.empty:
            return c

    row_entity = row.get("entity_signature", "")
    c["_entity_overlap"] = c["entity_signature"].fillna("").map(
        lambda value: base.entity_overlap(row_entity, value)
    )

    # Original company-event logic:
    # if at least one entity-overlap candidate >= .34 exists, discard all others.
    # We preserve that exact fallback behaviour, but avoid computing _shared for
    # discarded candidates.
    if a_type == "company_event":
        entity_candidates = c[c["_entity_overlap"] >= 0.34]
        if not entity_candidates.empty:
            c = entity_candidates.copy()

    row_text = row.get("clean_text", "")
    c["_shared"] = c["group_text"].fillna("").map(
        lambda value: base.shared_keyword_count(row_text, value)
    )

    return (
        c.sort_values(
            ["_entity_overlap", "_shared", "_days"],
            ascending=[False, False, True],
        )
        .head(config.max_candidate_groups)
    )


def read_pending(root: Path, include_review: bool = True):
    latest_path = root / "data" / "latest" / "collected_news.csv"
    members_path = root / "data" / "master" / "grouped_news_master.csv"

    if not latest_path.exists():
        raise FileNotFoundError(f"Missing Stage 01 latest file: {latest_path}")
    if not members_path.exists():
        raise FileNotFoundError(f"Missing Stage 02 master file: {members_path}")

    latest = base.prepare_articles(base.read_table(latest_path))
    members = base.read_table(members_path)

    rejected = latest["collection_status"].astype(str).eq("REJECTED")
    processable = latest[~rejected].copy()

    if not include_review:
        processable = processable[
            ~processable["collection_status"].astype(str).eq("REVIEW")
        ].copy()

    existing_ids = (
        set(members["news_id"].astype(str))
        if not members.empty and "news_id" in members.columns
        else set()
    )

    pending = processable[
        ~processable["news_id"].astype(str).isin(existing_ids)
    ].copy()

    pending = (
        pending.sort_values("published_datetime_parsed", ascending=True)
        .reset_index(drop=True)
    )
    return pending, len(latest), len(members)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Committed articles per batch. Default 100.",
    )
    parser.add_argument("--exclude-review", action="store_true")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    batch_size = max(1, int(args.batch_size))
    include_review = not args.exclude_review

    cfg = base.GroupingConfig(
        project_root=root,
        include_review_articles=include_review,
        auto_rebuild_on_schema_change=False,
        force_rebuild=False,
        save_database=True,
    )

    schema = base.existing_schema_version(cfg)
    if schema != base.SCHEMA_VERSION:
        raise RuntimeError(
            f"Stage 02 schema mismatch: existing={schema!r}, "
            f"expected={base.SCHEMA_VERSION!r}. "
            "Fast daily mode refuses to rebuild historical groups."
        )

    if cfg.lock_path.exists():
        raise RuntimeError(
            f"Stage 02 lock exists: {cfg.lock_path}\n"
            "Confirm no previous grouping process is active before removing a stale lock."
        )

    # Install safe performance optimisations into the existing production module.
    base.token_set = cached_token_set
    base.candidate_groups = fast_candidate_groups

    checkpoint_dir = root / "data" / "checkpoints" / "stage02_daily_fast_v2"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    batch_file = checkpoint_dir / "current_batch.csv"
    status_file = checkpoint_dir / "status.json"

    pending, latest_count, master_before = read_pending(root, include_review)
    initial_pending = len(pending)

    status = {
        "runner": "STAGE02_DAILY_FAST_RESUME_V2",
        "status": "RUNNING",
        "started_at": utc_now(),
        "latest_stage01_rows": latest_count,
        "master_rows_before": master_before,
        "initial_pending_rows": initial_pending,
        "remaining_rows": initial_pending,
        "batch_size": batch_size,
        "completed_batches": 0,
        "processed_this_run": 0,
        "historical_rebuild": False,
        "methodology_changed": False,
    }
    atomic_json(status_file, status)

    print("=" * 80)
    print("STAGE 02 - FAST RESUMABLE DAILY GROUPING v2")
    print("=" * 80)
    print(f"Latest Stage01 rows : {latest_count}")
    print(f"Master rows before  : {master_before}")
    print(f"Pending rows        : {initial_pending}")
    print(f"Batch size          : {batch_size}")
    print("Historical rebuild  : DISABLED")
    print("Grouping thresholds : UNCHANGED")
    print("=" * 80, flush=True)

    if initial_pending == 0:
        status.update({"status": "SUCCESS", "completed_at": utc_now()})
        atomic_json(status_file, status)
        print("Nothing pending. Stage 02 is already current.")
        return 0

    while True:
        pending, _, _ = read_pending(root, include_review)
        before = len(pending)
        if before == 0:
            break

        batch_no = status["completed_batches"] + 1
        batch = pending.head(batch_size).copy()
        batch.to_csv(batch_file, index=False, encoding="utf-8-sig")

        print(
            f"\n[BATCH {batch_no}] {len(batch)} article(s) "
            f"| remaining before batch: {before}",
            flush=True,
        )

        result = base.run_news_grouping(
            base.GroupingConfig(
                project_root=root,
                input_path=batch_file,
                include_review_articles=include_review,
                auto_rebuild_on_schema_change=False,
                force_rebuild=False,
                save_database=True,
            )
        )

        remaining, _, master_now = read_pending(root, include_review)
        after = len(remaining)
        committed = before - after

        if committed <= 0:
            raise RuntimeError(
                "The batch returned without reducing pending articles. "
                "Stopped to avoid an infinite retry loop."
            )

        status.update({
            "completed_batches": batch_no,
            "processed_this_run": initial_pending - after,
            "remaining_rows": after,
            "master_rows_current": master_now,
            "last_grouping_run_id": result["meta"]["grouping_run_id"],
            "updated_at": utc_now(),
        })
        atomic_json(status_file, status)

        print(
            f"[BATCH {batch_no}] COMMITTED | "
            f"{status['processed_this_run']}/{initial_pending} completed | "
            f"{after} remaining",
            flush=True,
        )

    batch_file.unlink(missing_ok=True)
    status.update({
        "status": "SUCCESS",
        "remaining_rows": 0,
        "completed_at": utc_now(),
    })
    atomic_json(status_file, status)

    final_pending, _, final_master = read_pending(root, include_review)

    print("\n" + "=" * 80)
    print("STAGE 02 FAST DAILY GROUPING COMPLETED")
    print("=" * 80)
    print(f"Processed this run : {status['processed_this_run']}")
    print(f"Completed batches  : {status['completed_batches']}")
    print(f"Master rows now    : {final_master}")
    print(f"Pending rows now   : {len(final_pending)}")
    print("=" * 80)

    if len(final_pending):
        raise RuntimeError("Stage 02 finished with pending rows remaining.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
