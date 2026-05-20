"""
ui.py
─────
Streamlit dashboard for the LLM Output Arbitration System.

Layout
──────
  Sidebar  — API URL config + live KPI snapshot
  Tab 1    — Execution Zone: submit prompt/output, view annotated verdict
  Tab 2    — Analytics: donut chart, score histogram, daily volume, overrule trends
  Tab 3    — Audit History: searchable table of recent runs

Run with:
  streamlit run ui.py
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Page configuration  (must be the very first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="LLM Arbitration System",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Styling
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    .verdict-card {
        padding: 1rem 1.5rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    .approve-card  { background: #d4edda; border-left: 4px solid #28a745; }
    .revise-card   { background: #fff3cd; border-left: 4px solid #ffc107; }
    .reject-card   { background: #f8d7da; border-left: 4px solid #dc3545; }
    .issue-block   { background: #f8f9fa; padding: 0.75rem; border-radius: 6px; margin: 0.5rem 0; }
    .dim-score     { font-size: 2rem; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Session-state defaults
# ─────────────────────────────────────────────────────────────────────────────

if "last_result" not in st.session_state:
    st.session_state["last_result"] = None
if "api_base" not in st.session_state:
    st.session_state["api_base"] = "http://localhost:8000"

# ─────────────────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────────────────


def api_url(path: str) -> str:
    return f"{st.session_state['api_base']}{path}"


def call_arbitrate(prompt: str, llm_output: str) -> Dict[str, Any]:
    resp = requests.post(
        api_url("/v1/arbitrate"),
        json={"prompt": prompt, "llm_output": llm_output},
        timeout=600,
    )
    resp.raise_for_status()
    return resp.json()


def call_analytics() -> Dict[str, Any]:
    resp = requests.get(api_url("/v1/analytics"), timeout=30)
    resp.raise_for_status()
    return resp.json()


def call_run(run_id: str) -> Dict[str, Any]:
    resp = requests.get(api_url(f"/v1/runs/{run_id}"), timeout=30)
    resp.raise_for_status()
    return resp.json()


# ── Formatting helpers ───────────────────────────────────────────────────────


def severity_icon(severity: str) -> str:
    return {"low": "🟡", "medium": "🟠", "high": "🔴", "critical": "💥"}.get(severity, "⚪")


def action_label(action: str) -> str:
    return {"approve": "✅ APPROVED", "revise": "🔄 NEEDS REVISION", "reject": "❌ REJECTED"}.get(
        action, action.upper()
    )


def action_css_class(action: str) -> str:
    return {"approve": "approve-card", "revise": "revise-card", "reject": "reject-card"}.get(
        action, "revise-card"
    )


def score_color(score: int, max_score: int = 10) -> str:
    pct = score / max_score
    if pct >= 0.8:
        return "green"
    if pct >= 0.6:
        return "orange"
    return "red"


def render_critic_gauge(label: str, score: int, max_score: int, confidence: float) -> None:
    """Render a compact gauge + confidence row for one critic."""
    col_a, col_b = st.columns([3, 1])
    with col_a:
        pct = score / max_score
        st.progress(pct, text=f"{label}  {score}/{max_score}")
    with col_b:
        st.caption(f"conf: {confidence:.0%}")


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚖️ LLM Arbitration")
    st.caption("Multi-Agent Validation Pipeline")
    st.divider()

    new_base = st.text_input(
        "API Base URL",
        value=st.session_state["api_base"],
        help="URL of the running FastAPI arbitration server.",
    )
    if new_base != st.session_state["api_base"]:
        st.session_state["api_base"] = new_base

    st.divider()
    st.markdown("### Live Snapshot")

    try:
        _snap = call_analytics()
        _summary = _snap.get("summary", {})
        _dist = _snap.get("action_distribution", {})
        _total = max(sum(_dist.values()), 1)

        m1, m2 = st.columns(2)
        m1.metric("Total Runs", int(_summary.get("total_runs", 0) or 0))
        m2.metric("Avg Score", f"{_summary.get('avg_score', 0) or 0:.1f}/10")

        m3, m4 = st.columns(2)
        m3.metric("Approval Rate", f"{_dist.get('approve', 0) / _total:.0%}")
        m4.metric("Errors", int(_summary.get("total_errors", 0) or 0))

    except requests.exceptions.ConnectionError:
        st.warning("API offline")
    except Exception as e:
        st.caption(f"Snapshot error: {e}")

    st.divider()
    st.caption("Built with LangGraph · Instructor · FastAPI · Streamlit")
    st.caption("Gemini 3.1 Flash-Lite · Gemini 3.1 Flash-Lite · Llama 3 (Ollama)")


# ─────────────────────────────────────────────────────────────────────────────
# Main content — three tabs
# ─────────────────────────────────────────────────────────────────────────────

tab_exec, tab_analytics, tab_history = st.tabs(
    ["🔬 Execution Zone", "📊 Analytics", "📋 Audit History"]
)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Execution Zone
# ══════════════════════════════════════════════════════════════════════════════

with tab_exec:
    st.header("Submit LLM Output for Arbitration")
    st.markdown(
        "Paste the original prompt and the LLM response below. Three specialist critics "
        "evaluate it in parallel, followed by a Master Adjudicator that synthesises the findings."
    )

    # ── Input form ──────────────────────────────────────────────────────────
    with st.form("arbitration_form", clear_on_submit=False):
        col_prompt, col_output = st.columns(2)

        with col_prompt:
            prompt_in = st.text_area(
                "Original Prompt",
                height=220,
                placeholder="Enter the prompt that was sent to the LLM...",
                help="The user query or instruction given to the LLM being evaluated.",
            )

        with col_output:
            output_in = st.text_area(
                "LLM Output to Evaluate",
                height=220,
                placeholder="Paste the LLM's response here...",
                help="The generated text you want to arbitrate.",
            )

        submitted = st.form_submit_button(
            "⚖️  Run Arbitration", use_container_width=True, type="primary"
        )

    # ── Submission handler ───────────────────────────────────────────────────
    if submitted:
        if not prompt_in.strip() or not output_in.strip():
            st.error("Both the prompt and the LLM output are required.")
        else:
            with st.spinner("Running multi-agent arbitration pipeline — this may take 15–45 s..."):
                t0 = time.time()
                try:
                    result = call_arbitrate(prompt_in, output_in)
                    st.session_state["last_result"] = result
                    elapsed = time.time() - t0
                    st.success(f"Arbitration complete in {elapsed:.1f} s  (pipeline: {result.get('processing_ms', '?')} ms)")
                except requests.exceptions.ConnectionError:
                    st.error("Cannot reach the arbitration API. Is `uvicorn app:app` running?")
                    result = None
                except requests.exceptions.HTTPError as exc:
                    st.error(f"API returned an error: {exc.response.text[:400]}")
                    result = None
                except Exception as exc:
                    st.error(f"Unexpected error: {exc}")
                    result = None

    # ── Result display ───────────────────────────────────────────────────────
    result: Optional[Dict[str, Any]] = st.session_state.get("last_result")

    if result:
        verdict = result.get("final_verdict", {})
        action = verdict.get("recommended_action", "revise")
        overall = verdict.get("overall_score", 0)
        conf = verdict.get("confidence_level", 0.0)

        st.divider()

        # ── Headline verdict card ──────────────────────────────────────────
        css = action_css_class(action)
        st.markdown(
            f"""
            <div class="verdict-card {css}">
                <h2>{action_label(action)}</h2>
                <p>Overall Score: <strong>{overall}/10</strong> &nbsp;·&nbsp;
                Confidence: <strong>{conf:.0%}</strong> &nbsp;·&nbsp;
                {"⚡ Short-circuited (auto-pass)" if result.get("short_circuited") else "Full adjudication"}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── KPI row ────────────────────────────────────────────────────────
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Score", f"{overall}/10")
        k2.metric("Confidence", f"{conf:.0%}")
        k3.metric("Run ID", result.get("run_id", "—")[:8] + "…")
        k4.metric("Conflicts", len(result.get("conflicts", [])))
        k5.metric("Pipeline Errors", len(result.get("errors", [])))

        # ── Assessment summary ─────────────────────────────────────────────
        with st.expander("Assessment Summary", expanded=True):
            st.markdown(verdict.get("assessment_summary", "No summary available."))

        st.divider()

        # ── Critic scorecards ──────────────────────────────────────────────
        st.subheader("Critic Scorecards")

        dim_icons = {"accuracy": "🔎", "logic": "🧠", "completeness": "📋"}
        dim_names = {"accuracy": "Factual Accuracy", "logic": "Logical Consistency", "completeness": "Completeness"}
        dim_models = {"accuracy": "Gemini 3.1 Flash-Lite", "logic": "OpenAI GPT", "completeness": "Llama 3 (local)"}

        critic_cols = st.columns(3)
        for idx, report in enumerate(result.get("critic_reports", [])):
            dim = report.get("dimension", "unknown")
            icon = dim_icons.get(dim, "🤖")
            score = report.get("score", 0)
            conf_c = report.get("confidence", 0.0)
            n_issues = report.get("issues_count", 0)
            reasoning = report.get("reasoning", "")

            with critic_cols[idx % 3]:
                st.markdown(f"**{icon} {dim_names.get(dim, dim.title())}**")
                st.caption(f"Model: {dim_models.get(dim, '?')}")
                color = score_color(score, 5)
                st.markdown(f"<span class='dim-score' style='color:{color}'>{score}/5</span>", unsafe_allow_html=True)
                st.progress(score / 5)
                st.caption(f"Confidence: {conf_c:.0%}  |  Issues: {n_issues}")
                if conf_c == 0.0:
                    st.error("API failure — fallback report")
                with st.expander("Reasoning"):
                    st.markdown(reasoning[:800])

        st.divider()

        # ── Dimension score radar ──────────────────────────────────────────
        dim_scores = verdict.get("dimension_scores", {})
        if len(dim_scores) >= 2:
            st.subheader("Dimension Radar")
            cats = list(dim_scores.keys())
            vals = [dim_scores[c] for c in cats]
            fig_radar = go.Figure(
                data=go.Scatterpolar(
                    r=vals + [vals[0]],
                    theta=[dim_names.get(c, c) for c in cats] + [dim_names.get(cats[0], cats[0])],
                    fill="toself",
                    fillcolor="rgba(65, 105, 225, 0.25)",
                    line=dict(color="royalblue", width=2),
                )
            )
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 5], tickfont_size=10)
                ),
                showlegend=False,
                height=320,
                margin=dict(l=50, r=50, t=20, b=20),
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        st.divider()

        # ── Detected conflicts ─────────────────────────────────────────────
        conflicts = result.get("conflicts", [])
        if conflicts:
            st.subheader(f"⚠️  Detected Conflicts ({len(conflicts)})")
            for c in conflicts:
                st.warning(c)
        else:
            st.success("No inter-critic conflicts detected.")

        # ── Confirmed issues ───────────────────────────────────────────────
        confirmed = verdict.get("confirmed_issues", [])
        if confirmed:
            st.subheader(f"🚨  Confirmed Issues ({len(confirmed)})")
            for issue in confirmed:
                sev = issue.get("severity", "low")
                with st.expander(
                    f"{severity_icon(sev)}  [{sev.upper()}]  {issue.get('problem_description', '')[:90]}…"
                ):
                    st.markdown(f"**Quote:** `{issue.get('quote', '')}`")
                    st.markdown(f"**Problem:** {issue.get('problem_description', '')}")
        elif not result.get("short_circuited"):
            st.success("Adjudicator confirmed zero issues.")

        # ── Dismissed flags ────────────────────────────────────────────────
        dismissed = verdict.get("dismissed_flags", [])
        if dismissed:
            with st.expander(f"Dismissed / De-escalated Flags ({len(dismissed)})"):
                for flag in dismissed:
                    st.caption(f"• {flag}")

        # ── Pipeline errors ────────────────────────────────────────────────
        errors = result.get("errors", [])
        if errors:
            with st.expander(f"⚠️  Pipeline Warnings ({len(errors)})"):
                for err in errors:
                    st.warning(err)

        # ── Raw JSON ───────────────────────────────────────────────────────
        with st.expander("Raw API Response (JSON)"):
            st.json(result)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Analytics
# ══════════════════════════════════════════════════════════════════════════════

with tab_analytics:
    st.header("Telemetry & Analytics")

    if st.button("🔄  Refresh", key="refresh_analytics"):
        st.rerun()

    try:
        analytics_data = call_analytics()
        summary = analytics_data.get("summary", {})

        # ── Headline KPIs ──────────────────────────────────────────────────
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Runs",   int(summary.get("total_runs", 0) or 0))
        k2.metric("Avg Score",    f"{summary.get('avg_score', 0) or 0:.2f}/10")
        k3.metric("Avg Confidence", f"{(summary.get('avg_confidence', 0) or 0):.0%}")
        k4.metric("Pipeline Errors", int(summary.get("total_errors", 0) or 0))
        first_run = (summary.get("first_run") or "—")
        k5.metric("First Run", first_run[:10] if first_run != "—" else "—")

        st.divider()

        # ── Row 1: Verdict donut + Score histogram ─────────────────────────
        col_donut, col_hist = st.columns(2)

        with col_donut:
            st.subheader("Verdict Distribution")
            action_dist = analytics_data.get("action_distribution", {})
            if action_dist:
                fig_donut = px.pie(
                    values=list(action_dist.values()),
                    names=list(action_dist.keys()),
                    hole=0.42,
                    color=list(action_dist.keys()),
                    color_discrete_map={
                        "approve":  "#28a745",
                        "revise":   "#ffc107",
                        "reject":   "#dc3545",
                    },
                )
                fig_donut.update_traces(textposition="inside", textinfo="percent+label")
                fig_donut.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), showlegend=True)
                st.plotly_chart(fig_donut, use_container_width=True)
            else:
                st.info("No runs yet — submit an arbitration to populate charts.")

        with col_hist:
            st.subheader("Score Distribution (1–10)")
            score_dist = analytics_data.get("score_distribution", {})
            if score_dist:
                df_scores = pd.DataFrame(
                    [{"Score": int(k), "Count": v} for k, v in score_dist.items()]
                ).sort_values("Score")
                fig_hist = px.bar(
                    df_scores,
                    x="Score",
                    y="Count",
                    color="Score",
                    color_continuous_scale="RdYlGn",
                    range_color=[1, 10],
                    text="Count",
                )
                fig_hist.update_traces(textposition="outside")
                fig_hist.update_layout(
                    height=340,
                    margin=dict(l=0, r=0, t=10, b=0),
                    coloraxis_showscale=False,
                    xaxis=dict(tickmode="linear", dtick=1),
                )
                st.plotly_chart(fig_hist, use_container_width=True)
            else:
                st.info("No data yet.")

        st.divider()

        # ── Row 2: Daily volume + rolling avg score ────────────────────────
        daily = analytics_data.get("daily_volume", [])
        if daily:
            st.subheader("Daily Run Volume & Average Score (Last 30 Days)")
            df_daily = pd.DataFrame(daily)

            fig_vol = go.Figure()
            fig_vol.add_trace(
                go.Bar(
                    x=df_daily["date"],
                    y=df_daily["runs"],
                    name="Runs",
                    marker_color="steelblue",
                    opacity=0.8,
                    yaxis="y1",
                )
            )
            fig_vol.add_trace(
                go.Scatter(
                    x=df_daily["date"],
                    y=df_daily["avg_score"],
                    name="Avg Score",
                    mode="lines+markers",
                    line=dict(color="#f39c12", width=2.5),
                    marker=dict(size=6),
                    yaxis="y2",
                )
            )
            if "errors" in df_daily.columns:
                fig_vol.add_trace(
                    go.Bar(
                        x=df_daily["date"],
                        y=df_daily["errors"],
                        name="Errors",
                        marker_color="#e74c3c",
                        opacity=0.7,
                        yaxis="y1",
                    )
                )
            fig_vol.update_layout(
                yaxis=dict(title="Run Count", side="left"),
                yaxis2=dict(
                    title="Avg Score",
                    overlaying="y",
                    side="right",
                    range=[0, 10],
                    showgrid=False,
                ),
                legend=dict(orientation="h", x=0, y=1.12),
                barmode="stack",
                height=400,
                margin=dict(l=40, r=40, t=20, b=40),
            )
            st.plotly_chart(fig_vol, use_container_width=True)

        # ── Row 3: Agent overrule analysis ─────────────────────────────────
        st.divider()
        st.subheader("Agent Overrule Distribution")
        st.caption(
            "Shows how often the Adjudicator's recommended action differs from what a simple "
            "average of critic scores would suggest — a proxy for adjudicator 'overrule' rate."
        )

        recent_runs = analytics_data.get("recent_runs", [])
        if recent_runs and len(recent_runs) >= 3:
            df_recent = pd.DataFrame(recent_runs)
            df_recent["score_bucket"] = pd.cut(
                df_recent["overall_score"],
                bins=[0, 3, 5, 7, 10],
                labels=["1–3 (Reject)", "4–5 (Borderline)", "6–7 (Good)", "8–10 (Excellent)"],
            )
            bucket_counts = df_recent.groupby(["score_bucket", "recommended_action"]).size().reset_index(name="count")

            fig_overrule = px.bar(
                bucket_counts,
                x="score_bucket",
                y="count",
                color="recommended_action",
                barmode="group",
                color_discrete_map={"approve": "#28a745", "revise": "#ffc107", "reject": "#dc3545"},
                labels={"score_bucket": "Score Bucket", "count": "Run Count", "recommended_action": "Action"},
            )
            fig_overrule.update_layout(height=350, margin=dict(l=40, r=20, t=10, b=40))
            st.plotly_chart(fig_overrule, use_container_width=True)
        else:
            st.info("Accumulate more runs (≥ 3) to see overrule distribution.")

    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to the arbitration API. Is the FastAPI server running?")
    except Exception as exc:
        st.error(f"Failed to load analytics: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Audit History
# ══════════════════════════════════════════════════════════════════════════════

with tab_history:
    st.header("Audit Trail")
    st.caption("Searchable log of the last 20 arbitration runs with outcome summaries.")

    col_filter, col_refresh = st.columns([4, 1])
    with col_filter:
        filter_action = st.selectbox(
            "Filter by action",
            options=["All", "approve", "revise", "reject"],
            index=0,
        )
    with col_refresh:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔄 Refresh", key="refresh_history"):
            st.rerun()

    try:
        _hist_data = call_analytics()
        recent = _hist_data.get("recent_runs", [])

        if not recent:
            st.info("No runs recorded yet. Submit an arbitration in the Execution Zone.")
        else:
            df_hist = pd.DataFrame(recent)

            # Apply filter
            if filter_action != "All":
                df_hist = df_hist[df_hist["recommended_action"] == filter_action]

            if df_hist.empty:
                st.info(f"No runs with action '{filter_action}'.")
            else:
                # Format display columns
                action_emoji = {"approve": "✅", "revise": "🔄", "reject": "❌"}
                df_hist["Action"] = df_hist["recommended_action"].map(
                    lambda x: f"{action_emoji.get(x, '?')} {x.upper()}"
                )
                df_hist["Confidence"] = df_hist["confidence"].map(lambda x: f"{x:.0%}")
                df_hist["Error"] = df_hist["error_occurred"].map(lambda x: "⚠️ Yes" if x else "")
                df_hist["Time (ms)"] = df_hist.get("processing_ms", pd.Series()).fillna("—")

                display_df = df_hist[
                    ["created_at", "overall_score", "Confidence", "Action", "Error", "Time (ms)", "prompt_preview"]
                ].rename(
                    columns={
                        "created_at": "Timestamp",
                        "overall_score": "Score",
                        "prompt_preview": "Prompt Preview",
                    }
                )

                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Score": st.column_config.NumberColumn(format="%d/10"),
                        "Prompt Preview": st.column_config.TextColumn(width="large"),
                    },
                )

                # ── Drill-down: click to fetch full run ────────────────────
                st.divider()
                st.subheader("Drill-Down")
                run_id_input = st.text_input(
                    "Enter a Run ID to see full details",
                    placeholder="e.g. a1b2c3d4-…",
                )
                if run_id_input.strip():
                    with st.spinner("Fetching run…"):
                        try:
                            full_run = call_run(run_id_input.strip())
                            st.success(f"Run loaded — Score: {full_run['overall_score']}/10")

                            dd1, dd2 = st.columns(2)
                            with dd1:
                                st.markdown("**Prompt**")
                                st.code(full_run.get("prompt", ""), language=None)
                            with dd2:
                                st.markdown("**LLM Output**")
                                st.code(full_run.get("llm_output", ""), language=None)

                            with st.expander("Final Verdict (full JSON)"):
                                st.json(full_run.get("final_verdict", {}))

                            with st.expander("Raw Critiques (full JSON)"):
                                st.json(full_run.get("raw_critiques", []))

                        except requests.exceptions.HTTPError as exc:
                            if exc.response.status_code == 404:
                                st.error("Run not found — check the ID and try again.")
                            else:
                                st.error(f"API error: {exc.response.text[:300]}")
                        except Exception as exc:
                            st.error(f"Lookup failed: {exc}")

    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the arbitration API. Is the server running?")
    except Exception as exc:
        st.error(f"Failed to load audit history: {exc}")
