from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class WatchlistStore:
    """Local user-state store for Streamlit.

    The user-state database stays separate from the analytical research database,
    so watchlists, saved stories and chart notes cannot modify pipeline results.
    Existing v10 company watchlists are preserved and the extra v11 tables are
    created automatically on first run.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init(self):
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS user_watchlists (
                    watchlist_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT 'local_user',
                    name TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(user_id, name)
                );

                CREATE TABLE IF NOT EXISTS user_watchlist_items (
                    watchlist_id TEXT NOT NULL,
                    security_id TEXT NOT NULL,
                    priority TEXT NOT NULL DEFAULT 'NORMAL',
                    note TEXT DEFAULT '',
                    tags TEXT DEFAULT '',
                    added_at TEXT NOT NULL,
                    last_viewed_at TEXT,
                    PRIMARY KEY (watchlist_id, security_id),
                    FOREIGN KEY (watchlist_id)
                        REFERENCES user_watchlists(watchlist_id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS user_watchlist_news_items (
                    watchlist_id TEXT NOT NULL,
                    news_id TEXT NOT NULL,
                    group_id TEXT DEFAULT '',
                    title TEXT DEFAULT '',
                    source TEXT DEFAULT '',
                    url TEXT DEFAULT '',
                    security_id TEXT DEFAULT '',
                    priority TEXT NOT NULL DEFAULT 'NORMAL',
                    note TEXT DEFAULT '',
                    saved_at TEXT NOT NULL,
                    PRIMARY KEY (watchlist_id, news_id),
                    FOREIGN KEY (watchlist_id)
                        REFERENCES user_watchlists(watchlist_id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS user_chart_setups (
                    security_id TEXT PRIMARY KEY,
                    indicators TEXT DEFAULT '',
                    note TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                );
                """
            )
            count = conn.execute(
                "SELECT COUNT(*) FROM user_watchlists WHERE user_id='local_user'"
            ).fetchone()[0]
            if count == 0:
                now = _now()
                conn.execute(
                    """
                    INSERT INTO user_watchlists
                    (watchlist_id,user_id,name,description,created_at,updated_at)
                    VALUES ('WL_DEFAULT','local_user','My Watchlist',?,?,?)
                    """,
                    ("Companies and stories I want to monitor.", now, now),
                )

    # ------------------------------------------------------------------
    # Named watchlists
    # ------------------------------------------------------------------
    def lists(self) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql_query(
                """
                SELECT * FROM user_watchlists
                WHERE user_id='local_user'
                ORDER BY created_at
                """,
                conn,
            )

    def create(self, name: str, description: str = ""):
        name = (name or "").strip()
        if not name:
            return False, "Watchlist name cannot be empty."
        wid = "WL_" + uuid.uuid4().hex[:12].upper()
        now = _now()
        try:
            with self._conn() as conn:
                conn.execute(
                    """
                    INSERT INTO user_watchlists
                    (watchlist_id,user_id,name,description,created_at,updated_at)
                    VALUES (?,'local_user',?,?,?,?)
                    """,
                    (wid, name, (description or "").strip(), now, now),
                )
            return True, wid
        except sqlite3.IntegrityError:
            return False, "A watchlist with this name already exists."

    def rename(self, wid: str, name: str, description: str):
        name = (name or "").strip()
        if not name:
            return False, "Name cannot be empty."
        try:
            with self._conn() as conn:
                conn.execute(
                    """
                    UPDATE user_watchlists
                    SET name=?,description=?,updated_at=?
                    WHERE watchlist_id=?
                    """,
                    (name, (description or "").strip(), _now(), wid),
                )
            return True, "Saved."
        except sqlite3.IntegrityError:
            return False, "A watchlist with this name already exists."

    def delete(self, wid: str):
        with self._conn() as conn:
            conn.execute("DELETE FROM user_watchlists WHERE watchlist_id=?", (wid,))

    # ------------------------------------------------------------------
    # Companies
    # ------------------------------------------------------------------
    def items(self, wid: str) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql_query(
                """
                SELECT * FROM user_watchlist_items
                WHERE watchlist_id=?
                ORDER BY CASE priority WHEN 'HIGH' THEN 0 WHEN 'MEDIUM' THEN 1 ELSE 2 END,
                         added_at DESC
                """,
                conn,
                params=(wid,),
            )

    def add(self, wid: str, security_id: str, priority="NORMAL", note=""):
        security_id = (security_id or "").strip()
        if not security_id:
            return
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO user_watchlist_items
                (watchlist_id,security_id,priority,note,tags,added_at,last_viewed_at)
                VALUES (?,?,?,?, '', ?, NULL)
                ON CONFLICT(watchlist_id,security_id) DO UPDATE SET
                    priority=excluded.priority,
                    note=CASE WHEN excluded.note<>'' THEN excluded.note
                              ELSE user_watchlist_items.note END
                """,
                (wid, security_id, priority, (note or "").strip(), _now()),
            )

    def update_item(self, wid: str, security_id: str, priority: str, note: str):
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE user_watchlist_items SET priority=?,note=?
                WHERE watchlist_id=? AND security_id=?
                """,
                (priority, (note or "").strip(), wid, security_id),
            )

    def remove(self, wid: str, security_id: str):
        with self._conn() as conn:
            conn.execute(
                "DELETE FROM user_watchlist_items WHERE watchlist_id=? AND security_id=?",
                (wid, security_id),
            )

    def mark_viewed(self, wid: str):
        with self._conn() as conn:
            conn.execute(
                "UPDATE user_watchlist_items SET last_viewed_at=? WHERE watchlist_id=?",
                (_now(), wid),
            )

    # ------------------------------------------------------------------
    # Saved news stories
    # ------------------------------------------------------------------
    def news_items(self, wid: str) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql_query(
                """
                SELECT * FROM user_watchlist_news_items
                WHERE watchlist_id=?
                ORDER BY CASE priority WHEN 'HIGH' THEN 0 WHEN 'MEDIUM' THEN 1 ELSE 2 END,
                         saved_at DESC
                """,
                conn,
                params=(wid,),
            )

    def add_news(
        self,
        wid: str,
        news_id: str,
        group_id: str = "",
        title: str = "",
        source: str = "",
        url: str = "",
        security_id: str = "",
        priority: str = "NORMAL",
        note: str = "",
    ):
        news_id = (news_id or "").strip()
        if not news_id:
            return
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO user_watchlist_news_items
                (watchlist_id,news_id,group_id,title,source,url,security_id,priority,note,saved_at)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(watchlist_id,news_id) DO UPDATE SET
                    group_id=excluded.group_id,
                    title=excluded.title,
                    source=excluded.source,
                    url=excluded.url,
                    security_id=excluded.security_id,
                    priority=excluded.priority,
                    note=CASE WHEN excluded.note<>'' THEN excluded.note
                              ELSE user_watchlist_news_items.note END
                """,
                (
                    wid,
                    news_id,
                    (group_id or "").strip(),
                    (title or "").strip(),
                    (source or "").strip(),
                    (url or "").strip(),
                    (security_id or "").strip(),
                    priority,
                    (note or "").strip(),
                    _now(),
                ),
            )

    def update_news(self, wid: str, news_id: str, priority: str, note: str):
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE user_watchlist_news_items
                SET priority=?,note=?
                WHERE watchlist_id=? AND news_id=?
                """,
                (priority, (note or "").strip(), wid, news_id),
            )

    def remove_news(self, wid: str, news_id: str):
        with self._conn() as conn:
            conn.execute(
                "DELETE FROM user_watchlist_news_items WHERE watchlist_id=? AND news_id=?",
                (wid, news_id),
            )

    # ------------------------------------------------------------------
    # Chart setup / note
    # ------------------------------------------------------------------
    def chart_setup(self, security_id: str) -> dict:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT indicators,note,updated_at FROM user_chart_setups WHERE security_id=?",
                (security_id,),
            ).fetchone()
        if not row:
            return {"indicators": "", "note": "", "updated_at": ""}
        return {"indicators": row[0] or "", "note": row[1] or "", "updated_at": row[2] or ""}

    def save_chart_setup(self, security_id: str, indicators: str, note: str):
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO user_chart_setups(security_id,indicators,note,updated_at)
                VALUES (?,?,?,?)
                ON CONFLICT(security_id) DO UPDATE SET
                    indicators=excluded.indicators,
                    note=excluded.note,
                    updated_at=excluded.updated_at
                """,
                (security_id, indicators or "", (note or "").strip(), _now()),
            )
