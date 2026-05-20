"""
app.py
──────
FastAPI application for the LLM Output Arbitration System.

Endpoints
─────────
  POST /v1/arbitrate        Run the multi-agent pipeline on a prompt/output pair.
  GET  /v1/analytics        Retrieve aggregate telemetry from the audit trail.
  GET  /v1/runs/{run_id}    Fetch a single historic run by UUID.
  GET  /health              Liveness check.

Run with:
  uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import database
from graph import run_arbitration
from models import CriticReport, FinalVerdict

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Application
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="LLM Output Arbitration System",
    description=(
        "Multi-agent validation pipeline that routes LLM outputs through three "
        "specialist critics (Accuracy / Logic / Completeness) and a Master "
        "Adjudicator to produce a structured quality verdict."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Global exception handler  (surfaces unexpected errors as clean JSON)
# ─────────────────────────────────────────────────────────────────────────────


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception on %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Check server logs for details."},
    )


# ─────────────────────────────────────────────────────────────────────────────
# Startup / Shutdown
# ─────────────────────────────────────────────────────────────────────────────


@app.on_event("startup")
async def _startup() -> None:
    database.init_db()
    logger.info("LLM Arbitration API is ready.  Database: %s", database.DB_PATH.resolve())


# ─────────────────────────────────────────────────────────────────────────────
# Request / Response schemas
# ─────────────────────────────────────────────────────────────────────────────


class ArbitrateRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=32_000,
        description="The original prompt that was sent to the LLM.",
        examples=["Explain the causes of World War I in three paragraphs."],
    )
    llm_output: str = Field(
        ...,
        min_length=1,
        max_length=64_000,
        description="The LLM-generated response to be evaluated.",
    )


class CriticSummary(BaseModel):
    """Compact critic summary included in the arbitration response."""
    dimension: str
    score: int
    confidence: float
    issues_count: int
    reasoning: str


class ArbitrateResponse(BaseModel):
    run_id: str = Field(description="UUID of the persisted audit record.")
    final_verdict: Dict[str, Any] = Field(description="Full FinalVerdict as a JSON object.")
    critic_reports: List[CriticSummary] = Field(description="Compact summaries of each critic's report.")
    conflicts: List[str] = Field(description="Inter-critic conflicts detected by the conflict detector.")
    short_circuited: bool = Field(description="True if the adjudicator was bypassed via the short-circuit path.")
    processing_ms: int = Field(description="End-to-end pipeline wall-clock time in milliseconds.")
    errors: List[str] = Field(description="Non-fatal pipeline warnings (e.g. a critic API failure).")


class AnalyticsResponse(BaseModel):
    summary: Dict[str, Any]
    action_distribution: Dict[str, int]
    score_distribution: Dict[str, int]
    daily_volume: List[Dict[str, Any]]
    recent_runs: List[Dict[str, Any]]


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────


@app.post(
    "/v1/arbitrate",
    response_model=ArbitrateResponse,
    summary="Submit an LLM output for multi-agent arbitration",
    tags=["arbitration"],
)
async def arbitrate(request: ArbitrateRequest) -> ArbitrateResponse:
    """
    Run the full arbitration pipeline:

    1. Fan out to three parallel critic agents (Accuracy / Logic / Completeness).
    2. Detect inter-critic conflicts.
    3. Route to the Master Adjudicator **or** issue a short-circuit auto-pass.
    4. Persist the full run to the audit database.
    5. Return the verdict, critic summaries, conflicts, and pipeline metadata.

    **Graceful degradation**: if one or more critic APIs fail, the pipeline
    continues with the remaining reports and flags the failure in `errors`.
    """
    t_start = time.perf_counter()

    try:
        state = await run_arbitration(request.prompt, request.llm_output)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.error("Pipeline execution failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Arbitration pipeline error: {exc}")

    processing_ms = int((time.perf_counter() - t_start) * 1000)

    final_verdict: Optional[FinalVerdict] = state.get("final_verdict")
    if final_verdict is None:
        raise HTTPException(
            status_code=500,
            detail="Pipeline completed without producing a verdict. Check server logs.",
        )

    # Collect critic reports — filter out any None slots
    raw_critiques: List[CriticReport] = [
        r
        for r in (
            state.get("factual_report"),
            state.get("logic_report"),
            state.get("completeness_report"),
        )
        if r is not None
    ]

    has_errors = bool(state.get("errors"))

    # Persist to audit trail — failure here must not kill the response
    run_id: str
    try:
        run_id = database.save_arbitration_run(
            prompt=request.prompt,
            llm_output=request.llm_output,
            raw_critiques=raw_critiques,
            final_verdict=final_verdict,
            processing_ms=processing_ms,
            error_occurred=has_errors,
        )
    except Exception as db_exc:
        logger.error("Failed to persist arbitration run: %s", db_exc, exc_info=True)
        run_id = "PERSIST_FAILED"

    critic_summaries = [
        CriticSummary(
            dimension=r.dimension,
            score=r.score,
            confidence=r.confidence,
            issues_count=len(r.issues),
            reasoning=r.reasoning[:500],  # truncate for API response; full detail in DB
        )
        for r in raw_critiques
    ]

    return ArbitrateResponse(
        run_id=run_id,
        final_verdict=final_verdict.model_dump(),
        critic_reports=critic_summaries,
        conflicts=state.get("conflicts", []),
        short_circuited=state.get("short_circuited", False),
        processing_ms=processing_ms,
        errors=state.get("errors", []),
    )


@app.get(
    "/v1/analytics",
    response_model=AnalyticsResponse,
    summary="Retrieve telemetry aggregates from the audit trail",
    tags=["analytics"],
)
async def analytics() -> AnalyticsResponse:
    """
    Return aggregate statistics computed from all persisted arbitration runs:

    - **summary**: headline KPIs (total runs, average score, error rate, date range)
    - **action_distribution**: counts of approve / revise / reject verdicts
    - **score_distribution**: per-score histogram (1–10)
    - **daily_volume**: per-day run counts and average scores (last 30 days)
    - **recent_runs**: last 20 run previews for the audit history table
    """
    try:
        data = database.get_analytics()
        return AnalyticsResponse(**data)
    except Exception as exc:
        logger.error("Analytics query failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analytics query failed: {exc}")


@app.get(
    "/v1/runs/{run_id}",
    summary="Retrieve a single arbitration run by UUID",
    tags=["arbitration"],
)
async def get_run(run_id: str) -> Dict[str, Any]:
    """
    Return the full persisted record for a single arbitration run, including
    raw critique JSON blobs and the complete FinalVerdict.
    """
    try:
        run = database.get_run_by_id(run_id)
    except Exception as exc:
        logger.error("DB lookup failed for run %s: %s", run_id, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Database error: {exc}")

    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return run


@app.get(
    "/health",
    summary="Liveness check",
    tags=["ops"],
)
async def health_check() -> Dict[str, str]:
    """Returns 200 OK when the service is up. Used by load balancers and monitors."""
    return {"status": "healthy", "service": "llm-arbitration-api", "version": "1.0.0"}
