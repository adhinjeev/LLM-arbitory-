"""
models.py
─────────
Pydantic data models for the LLM Output Arbitration System.
Uses the instructor-compatible pattern so every model can be used directly
as a `response_model` argument in instructor-patched API calls.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ─────────────────────────────────────────────────────────────────────────────
# Atomic building blocks
# ─────────────────────────────────────────────────────────────────────────────


class CriticIssue(BaseModel):
    """
    A single, pinpointed problem identified by a critic agent.
    Designed to be concrete enough that a human or downstream agent can act on it.
    """

    quote: str = Field(
        description=(
            "The exact verbatim text segment from the LLM output that contains the issue. "
            "If the issue is structural (e.g. a missing section), use '[NO QUOTE — structural gap]'."
        ),
        min_length=1,
    )
    problem_description: str = Field(
        description=(
            "A clear, precise description of why this segment is problematic. "
            "Be specific: cite the nature of the error, not just that an error exists."
        ),
        min_length=10,
    )
    severity: Literal["low", "medium", "high", "critical"] = Field(
        description=(
            "Severity level — "
            "low: minor, doesn't materially affect quality; "
            "medium: notable, reduces credibility; "
            "high: significant, meaningfully misleads or omits; "
            "critical: fundamental, invalidates the response."
        )
    )


# ─────────────────────────────────────────────────────────────────────────────
# Per-dimension critic output
# ─────────────────────────────────────────────────────────────────────────────


class CriticReport(BaseModel):
    """
    Structured evaluation report produced by a single specialist critic agent.
    Each critic covers exactly one quality dimension.
    """

    dimension: Literal["accuracy", "logic", "completeness"] = Field(
        description="The evaluation dimension this report covers."
    )
    score: int = Field(
        ge=1,
        le=5,
        description=(
            "Quality score for this dimension: "
            "1 = very poor, 2 = poor, 3 = acceptable, 4 = good, 5 = excellent."
        ),
    )
    issues: List[CriticIssue] = Field(
        default_factory=list,
        description="Ordered list of specific issues found (most severe first).",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Critic's own confidence in this evaluation. "
            "0.0 = pure guess / evaluation failed; 1.0 = certain."
        ),
    )
    reasoning: str = Field(
        description=(
            "Concise narrative explaining the score — what was done well and what was lacking. "
            "Should be self-contained so the adjudicator can understand it without the full output."
        ),
        min_length=20,
    )

    @field_validator("score", mode="before")
    @classmethod
    def clamp_score(cls, v: int) -> int:
        """Silently clamp scores that arrive out of range due to LLM rounding errors."""
        return max(1, min(5, int(v)))

    @field_validator("confidence", mode="before")
    @classmethod
    def clamp_confidence(cls, v: float) -> float:
        return max(0.0, min(1.0, float(v)))

    @model_validator(mode="after")
    def warn_on_perfect_score_with_issues(self) -> "CriticReport":
        """
        Consistency guard: a perfect score (5) with high-severity issues is contradictory.
        Automatically reduce the score if the model contradicts itself.
        """
        if self.score == 5 and any(
            i.severity in ("high", "critical") for i in self.issues
        ):
            self.score = 4
        return self


# ─────────────────────────────────────────────────────────────────────────────
# Final adjudication verdict
# ─────────────────────────────────────────────────────────────────────────────


class FinalVerdict(BaseModel):
    """
    The definitive arbitration verdict produced by the Master Adjudicator after
    synthesising findings from all three critic agents.
    """

    overall_score: int = Field(
        ge=1,
        le=10,
        description=(
            "Holistic quality score: "
            "1–3 = serious problems, 4–5 = below expectations, "
            "6–7 = acceptable with gaps, 8–9 = high quality, 10 = near-perfect."
        ),
    )
    confidence_level: float = Field(
        ge=0.0,
        le=1.0,
        description="Aggregate confidence in this verdict (weighted across critic confidence values).",
    )
    confirmed_issues: List[CriticIssue] = Field(
        default_factory=list,
        description=(
            "Issues that survived adjudication review — corroborated by at least one critic "
            "or judged independently significant by the adjudicator."
        ),
    )
    dismissed_flags: List[str] = Field(
        default_factory=list,
        description=(
            "Issues raised by critics but dismissed. Each entry should state what was dismissed "
            "and the reason (e.g. 'Accuracy critic flagged X — dismissed: acceptable simplification')."
        ),
    )
    assessment_summary: str = Field(
        description=(
            "A concise (2–4 sentence) narrative summarising the overall quality and key findings. "
            "Should be suitable for display to an end-user or logged in an audit trail."
        ),
        min_length=30,
    )
    dimension_scores: Dict[str, int] = Field(
        default_factory=dict,
        description="Per-dimension scores forwarded from critic reports: {'accuracy': n, 'logic': n, 'completeness': n}.",
    )
    recommended_action: Literal["approve", "revise", "reject"] = Field(
        description=(
            "Actionable recommendation — "
            "approve: output is fit for use as-is; "
            "revise: output has fixable issues that should be addressed; "
            "reject: output has fundamental problems and should be discarded."
        )
    )

    @field_validator("overall_score", mode="before")
    @classmethod
    def clamp_overall_score(cls, v: int) -> int:
        return max(1, min(10, int(v)))

    @field_validator("confidence_level", mode="before")
    @classmethod
    def clamp_confidence_level(cls, v: float) -> float:
        return max(0.0, min(1.0, float(v)))

    @model_validator(mode="after")
    def align_action_with_score(self) -> "FinalVerdict":
        """
        Consistency guard: prevent logically incoherent verdict/action combinations.
        A score of 8+ should not recommend 'reject'; score ≤ 3 should not 'approve'.
        """
        if self.overall_score >= 8 and self.recommended_action == "reject":
            self.recommended_action = "revise"
        elif self.overall_score <= 3 and self.recommended_action == "approve":
            self.recommended_action = "reject"
        return self
