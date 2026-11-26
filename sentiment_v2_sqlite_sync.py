from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd

DB_CANDIDATES = [
    Path("data/database/stock_intelligence.db"),
    Path("stock_intelligence.db"),
]

CSV_CANDIDATES = [
    Path("data/latest/company_sentiment_results_v2.csv"),
    Path("data/master/company_sentiment_results_v2.csv"),
    Path("company_sentiment_results_v2.csv"),
    Path("outputs/company_sentiment_results_v2.csv"),
]

CURRENT_TABLE = "news_company_sentiment_v2"
MASTER_TABLE = "news_company_sentiment_v2_master"
RUNS_TABLE = "sentiment_v2_sync_runs"


def _find_first_existing(candidates: Iterable[Path], what: str) -> Path:
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not find {what}. Checked:\n" + "\n".join(f" - {p}" for p in candidates)
    )


def find_database() -> Path:
    return _find_first_existing(DB_CANDIDATES, "stock_intelligence.db")


def find_v2_csv() -> Path:
    return _find_first_existing(CSV_CANDIDATES, "company_sentiment_results_v2.csv")


def _clean_boolish(series: pd.Series) -> pd.Series:
    if series.empty:
        return series
    mapping = {
        True: 1, False: 0,
        "true": 1, "false": 0, "TRUE": 1, "FALSE": 0,
        "yes": 1, "no": 0, "YES": 1, "NO": 0,
        "1": 1, "0": 0, 1: 1, 0: 0,
    }
    mapped = series.map(mapping)
    if mapped.notna().sum() >= max(1, int(series.notna().sum() * 0.8)):
        return mapped.astype("Int64")
    return series


def prepare_v2_frame(df: pd.DataFrame) -> pd.DataFrame:
    required = {"news_id", "security_id", "sentiment_label_v2", "sentiment_score_v2"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            "Frozen Stage 04 v2 CSV is missing required columns: " + ", ".join(missing)
        )

    out = df.copy()
    out["news_id"] = out["news_id"].astype(str).str.strip()
    out["security_id"] = out["security_id"].astype(str).str.strip()

    dup = out.duplicated(["news_id", "security_id"], keep=False)
    if dup.any():
        sample = out.loc[dup, ["news_id", "security_id"]].head(20)
        raise ValueError(
            "Duplicate news_id + security_id pairs found in frozen v2 output. "
            "Do not silently collapse them.\n" + sample.to_string(index=False)
        )

    alias_map = {
        "sentiment_label_v2": "sentiment_label",
        "sentiment_score_v2": "sentiment_score",
        "sentiment_confidence_v2": "sentiment_confidence",
        "manual_review_required_v2": "manual_review_required",
        "sentiment_usable_05_v2": "sentiment_usable_downstream",
        "scored_at_v2": "scored_at",
    }
    for src, dst in alias_map.items():
        if src in out.columns:
            out[dst] = out[src]

    for col in [
        "manual_review_required_v2",
        "sentiment_usable_05_v2",
        "manual_review_required",
        "sentiment_usable_downstream",
        "rule_mixed",
    ]:
        if col in out.columns:
            out[col] = _clean_boolish(out[col])

    now = datetime.now().isoformat(timespec="seconds")
    out["sqlite_synced_at"] = now
    out["sqlite_schema_version"] = "STAGE04_V2_SQLITE_SYNC_V1"
    return out


def _sqlite_type(dtype) -> str:
    if pd.api.types.is_integer_dtype(dtype):
        return "INTEGER"
    if pd.api.types.is_float_dtype(dtype):
        return "REAL"
    return "TEXT"


def _ensure_table(conn: sqlite3.Connection, table: str, df: pd.DataFrame) -> None:
    col_defs = [f'"{col}" {_sqlite_type(df[col].dtype)}' for col in df.columns]
    create_sql = (
        f'CREATE TABLE IF NOT EXISTS "{table}" ('
        + ", ".join(col_defs)
        + ', PRIMARY KEY ("news_id", "security_id"))'
    )
    conn.execute(create_sql)

    existing = {
        row[1] for row in conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    }
    for col in df.columns:
        if col not in existing:
            conn.execute(
                f'ALTER TABLE "{table}" ADD COLUMN "{col}" {_sqlite_type(df[col].dtype)}'
            )


def _upsert_dataframe(conn: sqlite3.Connection, table: str, df: pd.DataFrame) -> None:
    cols = list(df.columns)
    quoted_cols = ", ".join(f'"{c}"' for c in cols)
    placeholders = ", ".join("?" for _ in cols)
    update_cols = [c for c in cols if c not in {"news_id", "security_id"}]
    updates = ", ".join(f'"{c}" = excluded."{c}"' for c in update_cols)

    sql = (
        f'INSERT INTO "{table}" ({quoted_cols}) VALUES ({placeholders}) '
        f'ON CONFLICT("news_id", "security_id") DO UPDATE SET {updates}'
    )

    values = []
    for row in df.itertuples(index=False, name=None):
        clean = []
        for v in row:
            if pd.isna(v):
                clean.append(None)
            elif hasattr(v, "item"):
                try:
                    clean.append(v.item())
                except Exception:
                    clean.append(v)
            else:
                clean.append(v)
        values.append(tuple(clean))
    conn.executemany(sql, values)


def _ensure_runs_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        f'''
        CREATE TABLE IF NOT EXISTS "{RUNS_TABLE}" (
            sync_run_id TEXT PRIMARY KEY,
            synced_at TEXT NOT NULL,
            source_csv TEXT NOT NULL,
            database_path TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            unique_news_count INTEGER,
            unique_security_count INTEGER,
            label_counts_json TEXT,
            notes TEXT
        )
        '''
    )


def sync_v2_to_sqlite(csv_path: Path | None = None, db_path: Path | None = None) -> dict:
    csv_path = Path(csv_path) if csv_path else find_v2_csv()
    db_path = Path(db_path) if db_path else find_database()

    raw = pd.read_csv(csv_path)
    df = prepare_v2_frame(raw)

    sync_run_id = "SENTV2SYNC_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    label_counts = (
        df["sentiment_label"].fillna("NULL").astype(str).value_counts().to_dict()
        if "sentiment_label" in df.columns else {}
    )

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        _ensure_table(conn, CURRENT_TABLE, df)
        _ensure_table(conn, MASTER_TABLE, df)
        _ensure_runs_table(conn)

        _upsert_dataframe(conn, CURRENT_TABLE, df)
        _upsert_dataframe(conn, MASTER_TABLE, df)

        conn.execute(
            f'''
            INSERT INTO "{RUNS_TABLE}" (
                sync_run_id, synced_at, source_csv, database_path, row_count,
                unique_news_count, unique_security_count, label_counts_json, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''',
            (
                sync_run_id,
                datetime.now().isoformat(timespec="seconds"),
                str(csv_path),
                str(db_path),
                int(len(df)),
                int(df["news_id"].nunique()),
                int(df["security_id"].nunique()),
                json.dumps(label_counts, sort_keys=True),
                "Frozen Stage 04 v2 to dedicated SQLite sync. Legacy v1 tables were not modified.",
            ),
        )
        conn.commit()

        count_current = conn.execute(
            f'SELECT COUNT(*) FROM "{CURRENT_TABLE}"'
        ).fetchone()[0]

        missing_after = conn.execute(
            f'''
            SELECT COUNT(*)
            FROM "{CURRENT_TABLE}"
            WHERE news_id IS NULL OR security_id IS NULL OR sentiment_label IS NULL
            '''
        ).fetchone()[0]

    return {
        "sync_run_id": sync_run_id,
        "source_csv": str(csv_path),
        "database": str(db_path),
        "source_rows": int(len(df)),
        "sqlite_current_rows": int(count_current),
        "unique_news": int(df["news_id"].nunique()),
        "unique_securities": int(df["security_id"].nunique()),
        "label_counts": label_counts,
        "rows_missing_key_or_label_after_sync": int(missing_after),
        "current_table": CURRENT_TABLE,
        "master_table": MASTER_TABLE,
        "runs_table": RUNS_TABLE,
        "legacy_table_overwritten": False,
    }


if __name__ == "__main__":
    result = sync_v2_to_sqlite()
    print("\n=== Stage 04 v2 SQLite Sync Result ===")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["rows_missing_key_or_label_after_sync"] != 0:
        raise SystemExit("Validation failed: missing key or label after sync.")
    print("\nPASS: Frozen Stage 04 v2 is now available in dedicated SQLite tables.")
