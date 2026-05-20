"""
database.py
───────────
SQLite persistence layer for the LLM Output Arbitration System.

Every arbitration run is stored in full so the system maintains a complete,
queryable audit trail — useful for compliance, debugging, and telemetry.

Design choices:
- WAL journal mode for concurrent reads alongside writes.
- Context-manager-based connections to ensure transactions are always committed
  or rolled back and connections are always closed.
- All Pydantic objects are stored as JSON blobs; deserialisation is the caller's
  responsibility.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

logger = logging.getLogger(__name__)

# Path of the audit database (relative to cwd; override via DB_PATH env-var if needed).
DB_PATH = Path("arbitration_audit.db")

# ─────────────────────────────────────────────────────────────────────────────
# Schema
# ─────────────────────────────────────────────────────────────────────────────

_DDL = """
CREATE TABLE IF NOT EXISTS arbitration_runs (
    id                  TEXT    PRIMARY KEY,
    created_at          TEXT    NOT NULL,           -- ISO-8601 UTC timestamp
    prompt              TEXT    NOT NULL,
    llm_output          TEXT    NOT NULL,
    raw_critiques       TEXT    NOT NULL,           -- JSON array of CriticReport.model_dump()
    final_verdict       TEXT    NOT NULL,           -- JSON of FinalVerdict.model_dump()
    overall_score       INTEGER NOT NULL,           -- denormalised for fast aggregation
    confidence          REAL    NOT NULL,           -- denormalised
    recommended_action  TEXT    NOT NULL,           -- approve | revise | reject
    processing_ms       INTEGER,                    -- wall-clock duration of the pipeline
    error_occurred      INTEGER NOT NULL DEFAULT 0  -- 1 if any agent failed during this run
);

CREATE INDEX IF NOT EXISTS idx_runs_created_at         ON arbitration_runs (created_at);
CREATE INDEX IF NOT EXISTS idx_runs_overall_score      ON arbitration_runs (overall_score);
CREATE INDEX IF NOT EXISTS idx_runs_recommended_action ON arbitration_runs (recommended_action);
"""


# ─────────────────────────────────────────────────────────────────────────────
# Connection management
# ─────────────────────────────────────────────────────────────────────────────


@contextmanager
def _connection() -> Generator[sqlite3.Connection, None, None]:
    """
    Yield a configured SQLite connection, committing on clean exit and
    rolling back on any exception.  WAL mode allows concurrent reads while
    a write is in progress.
    """
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA synchronous=NORMAL;")  # safe + faster than FULL
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────


def init_db() -> None:
    """
    Create the database schema if it does not already exist.
    Safe to call multiple times (all statements use IF NOT EXISTS).
    """
    with _connection() as conn:
        conn.executescript(_DDL)
    logger.info("Database initialised at %s", DB_PATH.resolve())


def save_arbitration_run(
    *,
    prompt: str,
    llm_output: str,
    raw_critiques: list,          # list[CriticReport] — serialised here
    final_verdict: Any,           # FinalVerdict — serialised here
    processing_ms: Optional[int] = None,
    error_occurred: bool = False,
) -> str:
    """
    Persist a completed arbitration run to the audit database.

    Parameters
    ----------
    prompt          : The original user prompt submitted for evaluation.
    llm_output      : The LLM-generated text that was evaluated.
    raw_critiques   : List of CriticReport Pydantic objects.
    final_verdict   : FinalVerdict Pydantic object.
    processing_ms   : Wall-clock pipeline duration in milliseconds.
    error_occurred  : True if any agent returned a zero-confidence fallback.

    Returns
    -------
    run_id : UUID string that uniquely identifies this run.
    """
    run_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    # Serialise Pydantic models to JSON-safe dicts
    critiques_json = json.dumps(
        [r.model_dump() if hasattr(r, "model_dump") else r for r in raw_critiques]
    )
    verdict_json = (
        final_verdict.model_dump_json()
        if hasattr(final_verdict, "model_dump_json")
        else json.dumps(final_verdict)
    )

    with _connection() as conn:
        conn.execute(
            """
            INSERT INTO arbitration_runs
                (id, created_at, prompt, llm_output, raw_critiques, final_verdict,
                 overall_score, confidence, recommended_action, processing_ms, error_occurred)
            VALUES
                (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                created_at,
                prompt,
                llm_output,
                critiques_json,
                verdict_json,
                int(final_verdict.overall_score),
                float(final_verdict.confidence_level),
                final_verdict.recommended_action,
                processing_ms,
                int(error_occurred),
            ),
        )

    logger.info("Saved run %s (score=%d, action=%s)", run_id, final_verdict.overall_score, final_verdict.recommended_action)
    return run_id


def get_run_by_id(run_id: str) -> Optional[Dict[str, Any]]:
    """
    Retrieve a single arbitration run by its UUID.

    Returns None if the run does not exist.
    JSON blob fields are deserialised automatically.
    """
    with _connection() as conn:
        row = conn.execute(
            "SELECT * FROM arbitration_runs WHERE id = ?", (run_id,)
        ).fetchone()

    if row is None:
        return None

    result = dict(row)
    result["raw_critiques"] = json.loads(result["raw_critiques"])
    result["final_verdict"] = json.loads(result["final_verdict"])
    return result


def get_recent_runs(limit: int = 50) -> List[Dict[str, Any]]:
    """Return the most recent *limit* runs, newest first, with JSON blobs deserialised."""
    with _connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM arbitration_runs
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    results = []
    for row in rows:
        r = dict(row)
        r["raw_critiques"] = json.loads(r["raw_critiques"])
        r["final_verdict"] = json.loads(r["final_verdict"])
        results.append(r)
    return results


def get_analytics() -> Dict[str, Any]:
    """
    Compute aggregate telemetry metrics from the full audit trail.

    Returns a dictionary suitable for serialisation to JSON, covering:
    - summary   : headline KPIs (count, averages, error rate, date range)
    - action_distribution : counts per recommended action
    - score_distribution  : counts per score value (1–10)
    - daily_volume        : per-day run count + average score (last 30 days)
    - recent_runs         : last 20 run previews (no blobs) for the UI table
    """
    with _connection() as conn:

        # ── Headline KPIs ──────────────────────────────────────────────────
        summary_row = conn.execute(
            """
            SELECT
                COUNT(*)             AS total_runs,
                ROUND(AVG(overall_score), 2) AS avg_score,
                ROUND(AVG(confidence), 4)    AS avg_confidence,
                SUM(error_occurred)          AS total_errors,
                MIN(created_at)              AS first_run,
                MAX(created_at)              AS last_run
            FROM arbitration_runs
            """
        ).fetchone()
        summary = dict(summary_row) if summary_row else {}

        # ── Action distribution ────────────────────────────────────────────
        action_rows = conn.execute(
            """
            SELECT recommended_action, COUNT(*) AS cnt
            FROM arbitration_runs
            GROUP BY recommended_action
            """
        ).fetchall()
        action_distribution: Dict[str, int] = {
            r["recommended_action"]: r["cnt"] for r in action_rows
        }

        # ── Score histogram (buckets 1–10) ─────────────────────────────────
        score_rows = conn.execute(
            """
            SELECT overall_score, COUNT(*) AS cnt
            FROM arbitration_runs
            GROUP BY overall_score
            ORDER BY overall_score
            """
        ).fetchall()
        score_distribution: Dict[str, int] = {
            str(r["overall_score"]): r["cnt"] for r in score_rows
        }

        # ── Daily run volume (last 30 days) ────────────────────────────────
        daily_rows = conn.execute(
            """
            SELECT
                DATE(created_at)             AS date,
                COUNT(*)                     AS runs,
                ROUND(AVG(overall_score), 2) AS avg_score,
                SUM(error_occurred)          AS errors
            FROM arbitration_runs
            WHERE created_at >= DATE('now', '-30 days')
            GROUP BY DATE(created_at)
            ORDER BY date ASC
            """
        ).fetchall()
        daily_volume: List[Dict[str, Any]] = [dict(r) for r in daily_rows]

        # ── Recent run previews (no JSON blobs) ────────────────────────────
        recent_rows = conn.execute(
            """
            SELECT
                id,
                created_at,
                overall_score,
                confidence,
                recommended_action,
                processing_ms,
                error_occurred,
                SUBSTR(prompt, 1, 120)     AS prompt_preview,
                SUBSTR(llm_output, 1, 120) AS output_preview
            FROM arbitration_runs
            ORDER BY created_at DESC
            LIMIT 20
            """
        ).fetchall()
        recent_runs: List[Dict[str, Any]] = [dict(r) for r in recent_rows]

    return {
        "summary": summary,
        "action_distribution": action_distribution,
        "score_distribution": score_distribution,
        "daily_volume": daily_volume,
        "recent_runs": recent_runs,
    }


def delete_run(run_id: str) -> bool:
    """
    Hard-delete a single run from the audit trail.
    Returns True if a row was deleted, False if the run was not found.
    Intended for GDPR / data-scrubbing workflows only.
    """
    with _connection() as conn:
        cursor = conn.execute(
            "DELETE FROM arbitration_runs WHERE id = ?", (run_id,)
        )
    return cursor.rowcount > 0
