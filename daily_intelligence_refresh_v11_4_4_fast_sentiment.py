from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
AUDIT = DATA / "audit"

RUNNER_VERSION = "11.4.4"
STATUS = AUDIT / "daily_intelligence_refresh_v11_4_4_fast_sentiment_status.json"
STATUS_FALLBACK = AUDIT / "daily_intelligence_refresh_v11_4_4_fast_sentiment_status_fallback.json"
LOG = AUDIT / "daily_intelligence_refresh_v11_4_4_fast_sentiment.log"
LOCK = DATA / ".daily_intelligence_refresh_v11_4_4_fast_sentiment.lock"

LEGACY_LOCKS = [
    DATA / ".daily_intelligence_refresh.lock",
    DATA / ".daily_intelligence_refresh_v11_3_4.lock",
    DATA / ".daily_intelligence_refresh_v11_3_6.lock",
    DATA / ".daily_intelligence_refresh_v11_4_3_verified_historical_reference_fix.lock",
]

STAGES = [
    (
        "01 News Collection",
        lambda trigger: [
            sys.executable,
            "news_collection_pipeline_v3.py",
            "--trigger",
            trigger,
            "--lookback-days",
            "14",
            "--max-per-query",
            "50",
        ],
    ),
    (
        "02 Fast Resumable Story Grouping",
        lambda trigger: [
            sys.executable,
            "stage02_daily_fast_resume_v2.py",
            "--batch-size",
            "100",
        ],
    ),
    (
        "03 Bursa Company Matching v4.7.1",
        lambda trigger: [
            sys.executable,
            "news_stock_matching_pipeline_v4_7_1_verified_historical_reference_fix.py",
        ],
    ),
    (
        "04 Fast Cached Target-Specific Sentiment v2",
        lambda trigger: [
            sys.executable,
            "stage04_daily_fast_cached_sentiment_v1.py",
        ],
    ),
    (
        "05 SQLite Sentiment Sync",
        lambda trigger: [
            sys.executable,
            "sentiment_v2_sqlite_sync.py",
        ],
    ),
    (
        "06 Fast Cached Market Reaction v1.4",
        lambda trigger: [
            sys.executable,
            "stage05_daily_fast_cached_v2_1.py",
        ],
    ),
]

REQUIRED_FILES = [
    "news_collection_pipeline_v3.py",
    "news_grouping_pipeline_v3.py",
    "stage02_daily_fast_resume_v2.py",
    "news_stock_matching_pipeline_v4_7_1_verified_historical_reference_fix.py",
    "company_sentiment_pipeline_v2.py",
    "stage04_daily_fast_cached_sentiment_v1.py",
    "sentiment_v2_sqlite_sync.py",
    "price_reaction_pipeline_v1_4.py",
    "stage05_daily_fast_cached_v2_1.py",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def log_line(text: str) -> None:
    AUDIT.mkdir(parents=True, exist_ok=True)
    line = f"[{now_iso()}] {text}"
    try:
        with LOG.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def _json_write_with_retry(path: Path, payload: dict, attempts: int = 30) -> bool:
    """
    Windows-safe status writer.
    Streamlit may momentarily have the status JSON open while its live fragment
    polls. Retry atomic replacement instead of allowing a UI file lock to abort
    the production refresh.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=False)

    for attempt in range(attempts):
        tmp = path.parent / (
            f".{path.stem}.{os.getpid()}.{time.time_ns()}.{attempt}.tmp"
        )
        try:
            tmp.write_text(raw, encoding="utf-8")
            os.replace(tmp, path)
            return True
        except PermissionError:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            time.sleep(0.10)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            time.sleep(0.10)

    return False


def write_status(payload: dict) -> None:
    """
    Status telemetry is non-critical. A temporary Windows file-sharing conflict
    must never terminate Collection/Grouping/Matching/Sentiment/Reaction.
    """
    payload["updated_at"] = now_iso()

    if _json_write_with_retry(STATUS, payload):
        # Clear an older fallback after main status is healthy again.
        try:
            STATUS_FALLBACK.unlink(missing_ok=True)
        except Exception:
            pass
        return

    # Fall back to a second filename. App reads whichever status is newest.
    if _json_write_with_retry(STATUS_FALLBACK, payload, attempts=10):
        log_line("WARNING: main status file was temporarily locked; wrote fallback status.")
        return

    # Do not crash the production pipeline merely because the UI status file
    # could not be updated.
    log_line("WARNING: unable to persist refresh status after retries; pipeline continues.")


def read_lock_pid(path: Path):
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("pid="):
                return int(line.split("=", 1)[1].strip())
    except Exception:
        pass
    return None


def pid_is_running(pid) -> bool:
    if not pid:
        return False
    try:
        if os.name == "nt":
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


def clear_dead_lock(path: Path) -> bool:
    if not path.exists():
        return True
    pid = read_lock_pid(path)
    if pid and pid_is_running(pid):
        return False
    if pid:
        try:
            path.unlink(missing_ok=True)
            return True
        except Exception:
            return False
    return False


def acquire_lock() -> bool:
    DATA.mkdir(parents=True, exist_ok=True)

    for old_lock in LEGACY_LOCKS:
        if old_lock.exists() and not clear_dead_lock(old_lock):
            return False

    if LOCK.exists() and not clear_dead_lock(LOCK):
        return False

    LOCK.write_text(
        f"pid={os.getpid()}\nstarted={now_iso()}\nrunner={RUNNER_VERSION}\n",
        encoding="utf-8",
    )
    return True


def run_stage(name: str, cmd: list[str], state: dict) -> None:
    stage = {
        "name": name,
        "status": "RUNNING",
        "started_at": now_iso(),
        "finished_at": None,
        "return_code": None,
    }
    state["current_stage"] = name
    state["stages"].append(stage)
    write_status(state)
    log_line(f"START {name}: {' '.join(cmd)}")

    try:
        AUDIT.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as f:
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                f.write(line)
                f.flush()

        rc = proc.wait()
        stage["finished_at"] = now_iso()
        stage["return_code"] = rc
        stage["status"] = "SUCCESS" if rc == 0 else "FAILED"
        write_status(state)

        if rc != 0:
            raise RuntimeError(
                f"{name} failed with exit code {rc}. See {LOG}."
            )

        log_line(f"SUCCESS {name}")

    except Exception as exc:
        # Never leave a stage visually stuck at RUNNING after a real exception.
        stage["status"] = "FAILED"
        stage["finished_at"] = now_iso()
        stage["return_code"] = stage.get("return_code")
        stage["error"] = str(exc)
        write_status(state)
        raise


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trigger",
        choices=["manual", "scheduled"],
        default="scheduled",
    )
    parser.add_argument(
        "--start-stage",
        type=int,
        choices=range(1, len(STAGES) + 1),
        default=1,
        help=(
            "Resume from a specific stage. Earlier stages are marked as "
            "CARRIED_FORWARD and are not rerun."
        ),
    )
    return parser.parse_args()


def main(trigger: str = "scheduled", start_stage: int = 1) -> int:
    missing = [name for name in REQUIRED_FILES if not (ROOT / name).exists()]
    if missing:
        print("Missing required production files: " + ", ".join(missing))
        return 1

    if not acquire_lock():
        print("Another intelligence refresh is already running. No second run was started.")
        return 2

    carried = []
    if start_stage > 1:
        for idx, (name, _) in enumerate(STAGES, start=1):
            if idx < start_stage:
                carried.append(
                    {
                        "name": name,
                        "status": "CARRIED_FORWARD",
                        "started_at": None,
                        "finished_at": None,
                        "return_code": 0,
                        "note": "Previously completed; not rerun during recovery.",
                    }
                )

    state = {
        "runner_version": RUNNER_VERSION,
        "status": "RUNNING",
        "trigger": trigger,
        "start_stage": start_stage,
        "started_at": now_iso(),
        "finished_at": None,
        "current_stage": "Initialising",
        "stages": carried,
        "root": str(ROOT),
        "note": (
            "Optimized refresh with Windows-safe non-blocking status telemetry. "
            "Stage02 is fast/resumable; Stage03 is v4.7.1; Stage04 is production v2 with exact-text persistent FinBERT inference caching; "
            "Stage05 uses fixed fast-cached v2.1 while preserving v1.4 methodology. "
            "The locked ExtraTrees model is never retrained or tuned."
        ),
    }

    write_status(state)
    log_line("=" * 72)
    log_line(
        f"DAILY INTELLIGENCE REFRESH v{RUNNER_VERSION} STARTED "
        f"| trigger={trigger} | start_stage={start_stage}"
    )

    try:
        for idx, (name, cmd_factory) in enumerate(STAGES, start=1):
            if idx < start_stage:
                continue
            run_stage(name, cmd_factory(trigger), state)

        state["status"] = "SUCCESS"
        state["current_stage"] = "Completed"
        state["finished_at"] = now_iso()
        write_status(state)
        log_line(f"DAILY INTELLIGENCE REFRESH v{RUNNER_VERSION} COMPLETED")
        return 0

    except Exception as exc:
        state["status"] = "FAILED"
        state["current_stage"] = "Failed"
        state["finished_at"] = now_iso()
        state["error"] = str(exc)
        write_status(state)
        log_line(f"FAILED: {exc}")
        return 1

    finally:
        try:
            LOCK.unlink(missing_ok=True)
        except Exception:
            pass


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(main(args.trigger, args.start_stage))
