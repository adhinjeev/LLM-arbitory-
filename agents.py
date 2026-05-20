"""
agents.py
─────────
Specialist critic agents and the Master Adjudicator for the arbitration pipeline.

Routing matrix
──────────────
  Factual Accuracy Critic    → Google Gemini 3.1 Flash-Lite (cloud, high factual knowledge)
  Logical Consistency Critic → Google Gemini 3.1 Flash-Lite (cloud, strong reasoning)
  Completeness Critic        → Ollama / Llama 3             (local, coverage assessment)
  Master Adjudicator         → Google Gemini 3.1 Flash-Lite (cloud, synthesis + authority)

Each agent function:
  1. Builds a structured prompt appropriate for its dimension.
  2. Calls its designated LLM via an instructor-patched client.
  3. Returns a CriticReport (or FinalVerdict for the adjudicator) directly.
  4. Catches every exception and returns a zero-confidence fallback so the
     pipeline can continue even when one provider is unreachable.
"""

from __future__ import annotations

import logging
import os
from typing import List

import instructor
import google.generativeai as genai
from openai import OpenAI

from models import CriticIssue, CriticReport, FinalVerdict

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Client factories  (instantiated lazily to avoid import-time credential errors)
# ─────────────────────────────────────────────────────────────────────────────


def _gemini_client() -> instructor.Instructor:
    """instructor-patched Gemini client. Reads GEMINI_API_KEY from the environment."""
    genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
    return instructor.from_gemini(
        client=genai.GenerativeModel(
            model_name="models/gemini-3.1-flash-lite",
        ),
        mode=instructor.Mode.GEMINI_JSON,
    )


def _ollama_client() -> instructor.Instructor:
    """
    instructor-patched OpenAI-compatible client pointed at the local Ollama server.
    Uses JSON mode because Ollama's function-calling support is model-dependent.
    Override the host via the OLLAMA_BASE_URL environment variable.
    """
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    return instructor.from_openai(
        OpenAI(base_url=base_url, api_key="ollama"),
        mode=instructor.Mode.JSON,
    )


# ─────────────────────────────────────────────────────────────────────────────
# System prompts
# ─────────────────────────────────────────────────────────────────────────────

_ACCURACY_SYSTEM = """
You are a rigorous Factual Accuracy Critic embedded in a multi-agent LLM quality-assurance pipeline.

OBJECTIVE
Evaluate whether every claim, statistic, date, named entity, and factual assertion in the provided
LLM output is accurate and appropriately hedged where uncertainty exists.

SCORING RUBRIC (dimension = "accuracy")
  5 — Every verifiable claim is correct or explicitly hedged; no misleading statements.
  4 — Minor imprecision (e.g. approximate figures) with no materially misleading claims.
  3 — Notable errors that could mislead a non-expert reader.
  2 — Significant factual errors that undermine the response's credibility.
  1 — Pervasive fabrication, hallucination, or egregiously wrong claims.

ISSUE REPORTING
For each problem: quote the exact offending text, describe precisely why it is wrong
(cite the correct fact if you know it), and assign a severity.

CONFIDENCE
Reflect your own knowledge certainty. If the topic is obscure or outside your knowledge cutoff,
lower your confidence rather than pretending certainty you do not have.
""".strip()

_LOGIC_SYSTEM = """
You are a precise Logical Consistency Critic embedded in a multi-agent LLM quality-assurance pipeline.

OBJECTIVE
Evaluate whether the reasoning, arguments, inferences, and conclusions in the provided LLM output
are internally coherent and logically valid — regardless of factual accuracy.

SCORING RUBRIC (dimension = "logic")
  5 — All conclusions follow validly from stated premises; no contradictions or non-sequiturs.
  4 — Minor logical leaps that a careful reader could fill in; overall argument is sound.
  3 — Notable gaps or informal fallacies that weaken the argument.
  2 — Significant contradictions, circular reasoning, or unsupported causal claims.
  1 — Fundamental logical incoherence; argument is self-defeating or vacuous.

ISSUE REPORTING
Name the specific logical failure (e.g. "affirming the consequent", "false dichotomy",
"internal contradiction at line X vs line Y"). Quote the offending text precisely.

IMPORTANT
Do not penalise for factual errors — that is the Accuracy Critic's domain.
Focus purely on the internal logical structure of the argument.
""".strip()

_COMPLETENESS_SYSTEM = """
You are a thorough Completeness Critic embedded in a multi-agent LLM quality-assurance pipeline.

OBJECTIVE
Evaluate whether the LLM output fully addresses the original prompt in terms of:
  • Coverage   — are all explicit and implicit sub-questions answered?
  • Depth      — is each point developed sufficiently for the apparent audience?
  • Scope      — does the response stay on-topic without omitting critical context?

SCORING RUBRIC (dimension = "completeness")
  5 — Prompt is comprehensively addressed; no meaningful gaps.
  4 — Minor omissions that a follow-up question could easily fill.
  3 — Notable gaps that leave important aspects of the prompt unaddressed.
  2 — Significant coverage failures; a reader would be substantially misinformed.
  1 — Response fundamentally fails to address the prompt's core requirements.

ISSUE REPORTING
Describe what is missing or inadequately covered. Use '[NO QUOTE — structural gap]'
as the quote when the issue is something absent rather than something present.

IMPORTANT
Do not penalise for factual errors or logical weaknesses — those are other critics' domains.
Focus purely on whether the prompt is fully and sufficiently addressed.
""".strip()

_ADJUDICATOR_SYSTEM = """
You are the Master Adjudicator of an LLM output quality-assurance system.

You receive structured evaluation reports from three specialist critics:
  • Factual Accuracy Critic (GPT-4o)
  • Logical Consistency Critic (Claude Sonnet)
  • Completeness Critic (Llama 3)

YOUR RESPONSIBILITIES
  1. Weigh and reconcile any conflicting assessments across critics.
  2. Promote issues flagged by multiple critics — cross-corroboration raises confidence.
  3. Dismiss issues that appear overcritical, duplicated, or outside a critic's domain.
  4. Produce a holistic overall_score on a 1–10 scale reflecting combined performance.
  5. Assign a recommended_action:
       approve  → score 8–10, no high/critical confirmed issues
       revise   → score 4–7, or high issues that are fixable
       reject   → score 1–3, or critical issues that cannot be revised away

SCORING GUIDANCE
  8–10 : Excellent — fit for use with at most cosmetic revision.
  6–7  : Good — notable gaps but core value is sound.
  4–5  : Acceptable — real issues that should be addressed before deployment.
  1–3  : Problematic — significant errors undermine the output's usefulness.

Be decisive. Avoid hedging the recommended_action. The downstream system acts on it.
""".strip()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _fallback_critic(dimension: str, error: Exception) -> CriticReport:
    """Return a zero-confidence failure report when an API call cannot complete."""
    return CriticReport(
        dimension=dimension,  # type: ignore[arg-type]
        score=1,
        issues=[
            CriticIssue(
                quote="[EVALUATION FAILED — API UNAVAILABLE]",
                problem_description=f"{type(error).__name__}: {str(error)[:300]}",
                severity="critical",
            )
        ],
        confidence=0.0,
        reasoning=(
            f"This evaluation could not be completed because the {dimension} critic's "
            f"API call failed. Pipeline continues with zero-confidence fallback."
        ),
    )


def _user_message(prompt: str, llm_output: str, instruction: str) -> str:
    return (
        f"**ORIGINAL PROMPT**\n{prompt}\n\n"
        f"**LLM OUTPUT TO EVALUATE**\n{llm_output}\n\n"
        f"{instruction}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Critic agents
# ─────────────────────────────────────────────────────────────────────────────


def run_factual_accuracy_critic(prompt: str, llm_output: str) -> CriticReport:
    """
    Factual Accuracy Critic backed by Google Gemini 3.1 Flash-Lite.
    Evaluates every verifiable claim in the LLM output for correctness.
    Returns a zero-confidence fallback report on any API or parsing failure.
    """
    try:
        client = _gemini_client()
        report: CriticReport = client.chat.completions.create(
            messages=[
                {"role": "system", "content": _ACCURACY_SYSTEM},
                {
                    "role": "user",
                    "content": _user_message(
                        prompt,
                        llm_output,
                        "Evaluate the **factual accuracy** of this output and return your structured CriticReport.",
                    ),
                },
            ],
            response_model=CriticReport,
            max_retries=2,
        )
        report.dimension = "accuracy"
        logger.info("Accuracy critic complete — score=%d, issues=%d", report.score, len(report.issues))
        return report

    except Exception as exc:
        logger.error("Factual Accuracy Critic (Gemini) failed: %s", exc, exc_info=True)
        return _fallback_critic("accuracy", exc)


def run_logical_consistency_critic(prompt: str, llm_output: str) -> CriticReport:
    """
    Logical Consistency Critic backed by Google Gemini 3.1 Flash-Lite.
    Evaluates internal coherence, valid inference chains, and absence of contradictions.
    Returns a zero-confidence fallback report on any API or parsing failure.
    """
    try:
        client = _gemini_client()
        report: CriticReport = client.chat.completions.create(
            messages=[
                {"role": "system", "content": _LOGIC_SYSTEM},
                {
                    "role": "user",
                    "content": _user_message(
                        prompt,
                        llm_output,
                        "Evaluate the **logical consistency** of this output and return your structured CriticReport.",
                    ),
                }
            ],
            response_model=CriticReport,
            max_retries=2,
        )
        report.dimension = "logic"
        logger.info("Logic critic complete — score=%d, issues=%d", report.score, len(report.issues))
        return report

    except Exception as exc:
        logger.error("Logical Consistency Critic (Gemini) failed: %s", exc, exc_info=True)
        return _fallback_critic("logic", exc)


def run_completeness_critic(prompt: str, llm_output: str) -> CriticReport:
    """
    Completeness Critic backed by a local Ollama Llama 3 model.
    Evaluates coverage, depth, and scope against the original prompt.
    Returns a zero-confidence fallback if Ollama is unreachable.

    Fallback strategy: pipeline continues — the adjudicator weighs the
    remaining two reports and notes the missing completeness evaluation.
    """
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3")
    try:
        client = _ollama_client()
        report: CriticReport = client.chat.completions.create(
            model=ollama_model,
            temperature=0.1,
            messages=[
                {"role": "system", "content": _COMPLETENESS_SYSTEM},
                {
                    "role": "user",
                    "content": _user_message(
                        prompt,
                        llm_output,
                        "Evaluate the **completeness** of this output and return your structured CriticReport.",
                    ),
                },
            ],
            response_model=CriticReport,
            max_retries=2,
        )
        report.dimension = "completeness"
        logger.info("Completeness critic complete — score=%d, issues=%d", report.score, len(report.issues))
        return report

    except Exception as exc:
        logger.error("Completeness Critic (Ollama/%s) failed: %s", ollama_model, exc, exc_info=True)
        return _fallback_critic("completeness", exc)


# ─────────────────────────────────────────────────────────────────────────────
# Master Adjudicator
# ─────────────────────────────────────────────────────────────────────────────


def run_master_adjudicator(
    prompt: str,
    llm_output: str,
    reports: List[CriticReport],
    conflicts: List[str],
) -> FinalVerdict:
    """
    Master Adjudicator backed by Google Gemini 3.1 Flash-Lite.
    Synthesises all critic reports (plus detected conflicts) into a single
    authoritative FinalVerdict.

    Falls back to _heuristic_fallback_verdict() if the API call fails, ensuring
    the pipeline always produces a usable output.
    """
    # ── Build a rich, structured prompt for the adjudicator ─────────────────
    reports_block = "\n\n".join(
        (
            f"=== {r.dimension.upper()} CRITIC  "
            f"(score={r.score}/5 | confidence={r.confidence:.0%}) ===\n"
            f"Reasoning: {r.reasoning}\n"
            f"Issues ({len(r.issues)}):\n"
            + (
                "\n".join(
                    f"  [{i.severity.upper()}]  Quote: {repr(i.quote[:120])}\n"
                    f"           Problem: {i.problem_description}"
                    for i in r.issues
                )
                if r.issues
                else "  (none)"
            )
        )
        for r in reports
    )

    conflicts_block = (
        "\n".join(f"  • {c}" for c in conflicts) if conflicts else "  None detected."
    )

    user_content = (
        f"**ORIGINAL PROMPT**\n{prompt}\n\n"
        f"**LLM OUTPUT UNDER REVIEW**\n{llm_output}\n\n"
        f"**CRITIC REPORTS**\n{reports_block}\n\n"
        f"**DETECTED INTER-CRITIC CONFLICTS**\n{conflicts_block}\n\n"
        "Synthesise these findings into a definitive FinalVerdict."
    )

    try:
        client = _gemini_client()
        verdict: FinalVerdict = client.chat.completions.create(
            messages=[
                {"role": "system", "content": _ADJUDICATOR_SYSTEM},
                {"role": "user", "content": user_content},
            ],
            response_model=FinalVerdict,
            max_retries=2,
        )
        # Always enrich with dimension scores from the raw critic data
        verdict.dimension_scores = {r.dimension: r.score for r in reports}
        logger.info(
            "Adjudicator complete — overall_score=%d, action=%s",
            verdict.overall_score,
            verdict.recommended_action,
        )
        return verdict

    except Exception as exc:
        logger.error("Master Adjudicator (Gemini) failed: %s", exc, exc_info=True)
        return _heuristic_fallback_verdict(reports, str(exc))


def _heuristic_fallback_verdict(
    reports: List[CriticReport], error_msg: str
) -> FinalVerdict:
    """
    Compute a best-effort verdict from raw critic scores when the Adjudicator
    API is unavailable.

    Weighting rationale
    ───────────────────
    Accuracy   40 % — factual errors are the most consequential failure mode.
    Logic      35 % — incoherent reasoning fundamentally undermines any response.
    Completeness 25 % — incompleteness is important but less catastrophic.

    Confidence is penalised by 30 % because machine synthesis is missing.
    """
    weights = {"accuracy": 0.40, "logic": 0.35, "completeness": 0.25}
    weighted_sum = 0.0
    weight_total = 0.0
    all_issues: List[CriticIssue] = []
    dimension_scores: dict = {}

    for r in reports:
        w = weights.get(r.dimension, 0.33)
        # Each critic score is on 1–5; scale to 1–10 contribution
        weighted_sum += (r.score / 5.0) * 10.0 * w * max(r.confidence, 0.1)
        weight_total += w * max(r.confidence, 0.1)
        all_issues.extend(r.issues)
        dimension_scores[r.dimension] = r.score

    overall_raw = weighted_sum / weight_total if weight_total > 0 else 3.0
    overall = max(1, min(10, round(overall_raw)))

    avg_conf = sum(r.confidence for r in reports) / len(reports) if reports else 0.0
    penalised_conf = round(avg_conf * 0.70, 4)

    if overall >= 8:
        action = "approve"
    elif overall >= 5:
        action = "revise"
    else:
        action = "reject"

    high_sev_issues = [i for i in all_issues if i.severity in ("high", "critical")]

    return FinalVerdict(
        overall_score=overall,
        confidence_level=penalised_conf,
        confirmed_issues=high_sev_issues,
        dismissed_flags=[
            f"[HEURISTIC MODE] Adjudicator API unavailable — "
            f"error: {error_msg[:150]}. "
            "Scores computed via weighted average; adjudicator synthesis absent."
        ],
        assessment_summary=(
            f"[HEURISTIC FALLBACK] Adjudicator API was unreachable. "
            f"Score computed from critic scores — "
            f"accuracy={dimension_scores.get('accuracy', 'N/A')}/5, "
            f"logic={dimension_scores.get('logic', 'N/A')}/5, "
            f"completeness={dimension_scores.get('completeness', 'N/A')}/5. "
            f"Confidence is penalised. Re-run when API is available for a full verdict."
        ),
        dimension_scores=dimension_scores,
        recommended_action=action,
    )
