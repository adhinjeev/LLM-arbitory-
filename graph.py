"""
graph.py
────────
LangGraph StateGraph implementation of the arbitration pipeline.

Topology
────────
                        ┌─────────────────────┐
                        │        START         │
                        └──────────┬───────────┘
               ┌──────────────────┼──────────────────┐
               ▼                  ▼                   ▼
     [factual_critic]      [logic_critic]   [completeness_critic]
    (OpenAI GPT-4o)     (Anthropic Claude)  (Ollama / Llama 3)
               └──────────────────┼──────────────────┘
                                  ▼ (fan-in — all three complete first)
                        [conflict_detector]
                                  │
              ┌───────────────────┤
              │ (conditional)     │
              ▼                   ▼
  [short_circuit_pass]      [adjudicator]
  (all critics = 5/5)    (normal synthesis)
              └───────────────────┘
                                  ▼
                                 END

Key design decisions
────────────────────
1. Fan-out via multiple edges from START → LangGraph runs them concurrently.
2. Fan-in is implicit: conflict_detector only fires when all three upstream
   nodes have updated state (LangGraph barrier semantics).
3. The `errors` field uses an `operator.add` reducer so error lists from all
   parallel nodes are concatenated, not overwritten.
4. Short-circuit condition: all three critics must score 5/5 AND report zero
   issues AND have non-zero confidence. Any API failure disqualifies the route.
"""

from __future__ import annotations

import logging
import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from agents import (
    run_completeness_critic,
    run_factual_accuracy_critic,
    run_logical_consistency_critic,
    run_master_adjudicator,
)
from models import CriticReport, FinalVerdict

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# State schema
# ─────────────────────────────────────────────────────────────────────────────


class ArbitrationState(TypedDict):
    """
    Shared mutable state threaded through every node in the pipeline.

    Notes on reducers
    -----------------
    `errors` uses `Annotated[List[str], operator.add]` so that error messages
    from parallel nodes are *merged* rather than one overwriting another.
    All other fields are scalar — the last writer wins, but each is written
    by exactly one node so there is no conflict.
    """

    # ── Inputs ────────────────────────────────────────────────────────────
    prompt: str
    llm_output: str

    # ── Critic outputs (set by the three parallel critic nodes) ───────────
    factual_report: Optional[CriticReport]
    logic_report: Optional[CriticReport]
    completeness_report: Optional[CriticReport]

    # ── Conflict detector output ──────────────────────────────────────────
    conflicts: List[str]

    # ── Terminal verdict ──────────────────────────────────────────────────
    final_verdict: Optional[FinalVerdict]
    short_circuited: bool

    # ── Accumulated errors (merge-reducer so parallel writes don't clobber) ─
    errors: Annotated[List[str], operator.add]


# ─────────────────────────────────────────────────────────────────────────────
# Node implementations
# ─────────────────────────────────────────────────────────────────────────────


def node_factual_critic(state: ArbitrationState) -> Dict[str, Any]:
    """
    Run the Factual Accuracy Critic (OpenAI GPT-4o).
    Appends to errors if the critic returned a zero-confidence fallback.
    """
    logger.info("[node] factual_critic → starting")
    report = run_factual_accuracy_critic(state["prompt"], state["llm_output"])

    new_errors: List[str] = []
    if report.confidence == 0.0:
        msg = "Factual Accuracy Critic returned zero confidence (Gemini API failure)."
        logger.warning(msg)
        new_errors.append(msg)

    return {"factual_report": report, "errors": new_errors}


def node_logic_critic(state: ArbitrationState) -> Dict[str, Any]:
    """
    Run the Logical Consistency Critic (Anthropic Claude Sonnet).
    Appends to errors if the critic returned a zero-confidence fallback.
    """
    logger.info("[node] logic_critic → starting")
    report = run_logical_consistency_critic(state["prompt"], state["llm_output"])

    new_errors: List[str] = []
    if report.confidence == 0.0:
        msg = "Logical Consistency Critic returned zero confidence (Gemini API failure)."
        logger.warning(msg)
        new_errors.append(msg)

    return {"logic_report": report, "errors": new_errors}


def node_completeness_critic(state: ArbitrationState) -> Dict[str, Any]:
    """
    Run the Completeness Critic (Ollama / Llama 3, local).
    Appends to errors if Ollama is unreachable.
    """
    logger.info("[node] completeness_critic → starting")
    report = run_completeness_critic(state["prompt"], state["llm_output"])

    new_errors: List[str] = []
    if report.confidence == 0.0:
        msg = "Completeness Critic returned zero confidence (Ollama/Llama3 unavailable)."
        logger.warning(msg)
        new_errors.append(msg)

    return {"completeness_report": report, "errors": new_errors}


def node_conflict_detector(state: ArbitrationState) -> Dict[str, Any]:
    """
    Analyse all three critic reports for structural disagreements.

    Conflict types detected
    ───────────────────────
    HIGH_DIVERGENCE      — critics disagree by ≥ 3 points (out of 5)
    MODERATE_DIVERGENCE  — critics disagree by 2 points
    ISOLATED_CRITICAL    — only one critic flagged any critical-severity issues
    CONFIDENCE_MISMATCH  — a critic scores high but reports low confidence
    FAILED_CRITIC        — at least one critic returned a zero-confidence fallback
    """
    logger.info("[node] conflict_detector → analysing reports")

    reports: List[CriticReport] = [
        r
        for r in (
            state.get("factual_report"),
            state.get("logic_report"),
            state.get("completeness_report"),
        )
        if r is not None
    ]

    conflicts: List[str] = []

    # ── Failed-critic flag ─────────────────────────────────────────────────
    failed_dims = [r.dimension for r in reports if r.confidence == 0.0]
    if failed_dims:
        conflicts.append(
            f"FAILED_CRITIC: The following critics could not evaluate the output "
            f"and returned fallback reports: {failed_dims}. "
            "Adjudicator should weight their findings accordingly."
        )

    # Only meaningful conflict analysis if at least 2 critics responded properly
    valid_reports = [r for r in reports if r.confidence > 0.0]

    if len(valid_reports) >= 2:
        scores = [(r.dimension, r.score) for r in valid_reports]
        score_values = [s for _, s in scores]
        score_range = max(score_values) - min(score_values)
        score_summary = ", ".join(f"{d}={s}" for d, s in scores)

        if score_range >= 3:
            conflicts.append(
                f"HIGH_DIVERGENCE: Critic scores span {min(score_values)}–{max(score_values)}/5 "
                f"({score_summary}). Significant disagreement warrants careful adjudication."
            )
        elif score_range == 2:
            conflicts.append(
                f"MODERATE_DIVERGENCE: Critic scores vary by 2 points ({score_summary}). "
                "Adjudicator should examine dimension-specific reasoning."
            )

        # Isolated critical issues
        dims_with_critical = [
            r.dimension
            for r in valid_reports
            if any(i.severity == "critical" for i in r.issues)
        ]
        if len(dims_with_critical) == 1:
            conflicts.append(
                f"ISOLATED_CRITICAL: Only the '{dims_with_critical[0]}' critic flagged "
                "critical-severity issues. Adjudicator should verify whether this is justified "
                "or an overcritical assessment."
            )

        # Confidence-score mismatch (unreliable pass)
        for r in valid_reports:
            if r.score >= 4 and r.confidence < 0.40:
                conflicts.append(
                    f"CONFIDENCE_MISMATCH ({r.dimension}): score={r.score}/5 but "
                    f"confidence={r.confidence:.0%}. High score with low confidence "
                    "should not be treated as a reliable endorsement."
                )

    if conflicts:
        logger.warning("[node] conflict_detector — %d conflict(s) detected", len(conflicts))
    else:
        logger.info("[node] conflict_detector — no conflicts detected")

    return {"conflicts": conflicts}


def node_short_circuit_pass(state: ArbitrationState) -> Dict[str, Any]:
    """
    Emit an automatic high-confidence APPROVE verdict when all three critics
    independently rated the output as flawless (score=5, zero issues, confidence>0).

    Bypasses the adjudicator API call entirely, reducing latency and cost.
    """
    logger.info("[node] short_circuit_pass → all critics perfect, issuing auto-approve")

    valid_reports = [
        r
        for r in (
            state.get("factual_report"),
            state.get("logic_report"),
            state.get("completeness_report"),
        )
        if r is not None and r.confidence > 0.0
    ]

    avg_confidence = sum(r.confidence for r in valid_reports) / len(valid_reports)

    verdict = FinalVerdict(
        overall_score=10,
        confidence_level=round(avg_confidence, 4),
        confirmed_issues=[],
        dismissed_flags=[
            "No issues found by any critic. "
            "Short-circuit pass applied — adjudicator skipped to conserve API quota."
        ],
        assessment_summary=(
            "All three specialist critics independently evaluated this output at the highest "
            "quality level (5/5 on accuracy, logic, and completeness). No issues were identified. "
            "The output is approved without adjudication."
        ),
        dimension_scores={r.dimension: r.score for r in valid_reports},
        recommended_action="approve",
    )

    return {"final_verdict": verdict, "short_circuited": True}


def node_adjudicator(state: ArbitrationState) -> Dict[str, Any]:
    """
    Run the Master Adjudicator (GPT-4o) to synthesise all critic findings
    into a single authoritative FinalVerdict.
    Falls back to heuristic scoring if the API is unavailable.
    """
    logger.info("[node] adjudicator → synthesising findings")

    reports: List[CriticReport] = [
        r
        for r in (
            state.get("factual_report"),
            state.get("logic_report"),
            state.get("completeness_report"),
        )
        if r is not None
    ]

    verdict = run_master_adjudicator(
        prompt=state["prompt"],
        llm_output=state["llm_output"],
        reports=reports,
        conflicts=state.get("conflicts", []),
    )

    return {"final_verdict": verdict, "short_circuited": False}


# ─────────────────────────────────────────────────────────────────────────────
# Routing function
# ─────────────────────────────────────────────────────────────────────────────


def _route_after_conflict_detection(state: ArbitrationState) -> str:
    """
    Decide whether to short-circuit or route to the full adjudicator.

    Short-circuit conditions (ALL must be true):
      • All three critic reports are present.
      • All three critics have confidence > 0 (i.e., none failed).
      • All three critics gave score = 5.
      • All three critics reported zero issues.
      • No conflicts were detected.

    Any deviation from this sends the pipeline through the adjudicator.
    """
    reports = [
        state.get("factual_report"),
        state.get("logic_report"),
        state.get("completeness_report"),
    ]

    valid = [r for r in reports if r is not None and r.confidence > 0.0]

    if (
        len(valid) == 3
        and all(r.score == 5 for r in valid)
        and all(len(r.issues) == 0 for r in valid)
        and not state.get("conflicts")
    ):
        logger.info("[route] All conditions met → short_circuit_pass")
        return "short_circuit_pass"

    logger.info("[route] Standard path → adjudicator")
    return "adjudicator"


# ─────────────────────────────────────────────────────────────────────────────
# Graph construction
# ─────────────────────────────────────────────────────────────────────────────


def build_arbitration_graph() -> Any:
    """
    Compile and return the LangGraph StateGraph for the arbitration pipeline.

    Called once at module import time; the result is cached as
    `arbitration_graph` for reuse across requests.
    """
    workflow = StateGraph(ArbitrationState)

    # Register nodes
    workflow.add_node("factual_critic", node_factual_critic)
    workflow.add_node("logic_critic", node_logic_critic)
    workflow.add_node("completeness_critic", node_completeness_critic)
    workflow.add_node("conflict_detector", node_conflict_detector)
    workflow.add_node("short_circuit_pass", node_short_circuit_pass)
    workflow.add_node("adjudicator", node_adjudicator)

    # Fan-out: START fires all three critics in parallel
    workflow.add_edge(START, "factual_critic")
    workflow.add_edge(START, "logic_critic")
    workflow.add_edge(START, "completeness_critic")

    # Fan-in: conflict_detector waits for all three critics to complete
    workflow.add_edge("factual_critic", "conflict_detector")
    workflow.add_edge("logic_critic", "conflict_detector")
    workflow.add_edge("completeness_critic", "conflict_detector")

    # Conditional branch: short-circuit or full adjudication
    workflow.add_conditional_edges(
        "conflict_detector",
        _route_after_conflict_detection,
        {
            "short_circuit_pass": "short_circuit_pass",
            "adjudicator": "adjudicator",
        },
    )

    # Both terminal paths converge on END
    workflow.add_edge("short_circuit_pass", END)
    workflow.add_edge("adjudicator", END)

    compiled = workflow.compile()
    logger.info("Arbitration graph compiled successfully.")
    return compiled


# Module-level compiled graph — created once, reused for every request
arbitration_graph = build_arbitration_graph()


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────


async def run_arbitration(prompt: str, llm_output: str) -> ArbitrationState:
    """
    Execute the full arbitration pipeline for a given (prompt, llm_output) pair.

    Parameters
    ----------
    prompt     : The original prompt that was submitted to the LLM.
    llm_output : The LLM's response text to be evaluated.

    Returns
    -------
    The final ArbitrationState, fully populated with critic reports,
    conflict analysis, and the authoritative verdict.
    """
    if not prompt.strip():
        raise ValueError("prompt must not be blank")
    if not llm_output.strip():
        raise ValueError("llm_output must not be blank")

    initial_state: ArbitrationState = {
        "prompt": prompt,
        "llm_output": llm_output,
        "factual_report": None,
        "logic_report": None,
        "completeness_report": None,
        "conflicts": [],
        "final_verdict": None,
        "short_circuited": False,
        "errors": [],
    }

    logger.info("Arbitration pipeline → START (prompt_len=%d, output_len=%d)", len(prompt), len(llm_output))
    final_state: ArbitrationState = await arbitration_graph.ainvoke(initial_state)

    verdict = final_state.get("final_verdict")
    if verdict:
        logger.info(
            "Arbitration pipeline → END (score=%d, action=%s, short_circuit=%s)",
            verdict.overall_score,
            verdict.recommended_action,
            final_state.get("short_circuited"),
        )
    else:
        logger.error("Arbitration pipeline → END with no verdict produced.")

    return final_state
