"""Streamlit UI for the Talent Market Scout Agent with HITL pause & resume."""

from __future__ import annotations

import html
import json
import sys
import uuid
from pathlib import Path
from typing import Any

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

# Ensure src/ is importable when running `streamlit run app.py` directly
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from talent_scout.analytics import sanitize_markdown_currency  # noqa: E402
from talent_scout.graph import build_graph  # noqa: E402

st.set_page_config(
    page_title="Talent Market Scout Agent",
    page_icon="🧭",
    layout="wide",
)

# Dark-theme enterprise SaaS styling
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    .tms-header {
        margin-bottom: 1.1rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.10);
    }
    .tms-title {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0 0 0.25rem 0;
        line-height: 1.2;
    }
    .tms-subtitle {
        font-size: 0.92rem;
        color: rgba(250, 250, 250, 0.68);
        margin: 0;
    }
    .tms-section-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: rgba(250, 250, 250, 0.58);
        margin: 1.25rem 0 0.55rem 0;
    }
    .tms-badge {
        display: inline-block;
        padding: 0.18rem 0.62rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        vertical-align: middle;
    }
    .tms-badge-high, .tms-badge-favourable {
        background: rgba(34, 197, 94, 0.16);
        color: #4ade80;
        border: 1px solid rgba(74, 222, 128, 0.35);
    }
    .tms-badge-medium, .tms-badge-competitive {
        background: rgba(245, 158, 11, 0.16);
        color: #fbbf24;
        border: 1px solid rgba(251, 191, 36, 0.35);
    }
    .tms-badge-low, .tms-badge-hard {
        background: rgba(239, 68, 68, 0.16);
        color: #f87171;
        border: 1px solid rgba(248, 113, 113, 0.35);
    }
    .tms-skill-pill {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        margin: 0.2rem 0.3rem 0.2rem 0;
        border-radius: 6px;
        font-size: 0.84rem;
        font-weight: 500;
        background: rgba(59, 130, 246, 0.14);
        color: #93c5fd;
        border: 1px solid rgba(147, 197, 253, 0.28);
    }
    .tms-outlook-card {
        padding: 1rem 1.15rem;
        border-radius: 10px;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.12);
        margin-bottom: 0.75rem;
    }
    .tms-rec-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: rgba(250, 250, 250, 0.55);
        margin-bottom: 0.15rem;
    }
    .tms-rec-value {
        font-size: 1.02rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _badge_html(label: str, variant: str) -> str:
    safe_label = html.escape(label)
    return f'<span class="tms-badge tms-badge-{variant}">{safe_label}</span>'


def _confidence_variant(confidence: str) -> str:
    return {"High": "high", "Medium": "medium", "Low": "low"}.get(confidence, "low")


def _outlook_variant(rating: str) -> str:
    return {
        "Favourable": "favourable",
        "Competitive": "competitive",
        "Hard to fill": "hard",
    }.get(rating, "competitive")


def _render_dashboard(res: dict[str, Any], brief: Any, md_text: str) -> None:
    metrics = res.get("aggregated_metrics") or brief.metrics_snapshot or {}
    sal = metrics.get("salary") or {}
    outlook_signals = metrics.get("outlook_signals") or {}
    total_postings = metrics.get("total_postings", 0)
    recent_7d = metrics.get("recent_7d_count", 0)
    recent_7d_pct = outlook_signals.get("recent_7d_pct", 0.0)
    distinct_employers = outlook_signals.get("distinct_employers", len(metrics.get("top_employers") or []))
    disclosure_pct = sal.get("disclosure_pct", 0.0)
    disclosed_count = sal.get("disclosed_count", 0)

    st.success("Market Brief Ready")

    # Header for generated brief
    st.subheader(f"{brief.role} — {brief.location}")
    st.markdown(sanitize_markdown_currency(brief.summary))

    # 1. Market Overview (4 KPI cards from actual backend metrics)
    st.markdown('<div class="tms-section-label">Market Overview</div>', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Relevant Postings", f"{total_postings}")
    with k2:
        st.metric("Distinct Employers", f"{distinct_employers}")
    with k3:
        st.metric("Recent 7-Day Postings", f"{recent_7d}", f"{recent_7d_pct}% of total")
    with k4:
        st.metric("Salary Disclosure Rate", f"{disclosure_pct}%", f"{disclosed_count} of {total_postings} postings")

    # 2. Hiring Outlook (visually distinct with separated signals & criteria)
    st.markdown('<div class="tms-section-label">Hiring Outlook (Evidence-Based Interpretation)</div>', unsafe_allow_html=True)
    outlook = brief.hiring_outlook
    badge = _badge_html(outlook.rating, _outlook_variant(outlook.rating))
    st.markdown(
        f"""
        <div class="tms-outlook-card">
            <div style="margin-bottom: 0.45rem;">{badge}
                <span style="margin-left: 0.55rem; font-size: 0.98rem; font-weight: 500;">
                    {html.escape(sanitize_markdown_currency(outlook.reason))}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    sig_col, crit_col = st.columns(2)
    with sig_col:
        with st.container(border=True):
            st.caption("Observed Market Signals")
            st.write(sanitize_markdown_currency(outlook.observed_signals) or outlook_signals.get("observed_summary", "N/A"))
    with crit_col:
        with st.container(border=True):
            st.caption("Classification Criteria")
            st.write(outlook_signals.get("criteria", "Standard volume and employer competition thresholds."))

    # 3. Key Market Insights (clean individual cards + expandable full evidence)
    st.markdown('<div class="tms-section-label">Key Market Insights</div>', unsafe_allow_html=True)
    for item in brief.insights:
        with st.container(border=True):
            conf_badge = _badge_html(f"{item.confidence} confidence", _confidence_variant(item.confidence))
            st.markdown(
                f"**{html.escape(item.category)}** &nbsp; {conf_badge} &nbsp; "
                f"<span style='color: rgba(250,250,250,0.62); font-size: 0.85rem;'>· {item.posting_count} postings</span>",
                unsafe_allow_html=True,
            )
            st.write(sanitize_markdown_currency(item.finding))

            if item.evidence_refs or item.supporting_posting_ids:
                shown_refs = len(item.evidence_refs)
                total_ids = len(item.supporting_posting_ids)
                if shown_refs > 0 and shown_refs < item.posting_count:
                    ev_label = f"Showing {shown_refs} of {item.posting_count} examples"
                elif shown_refs > 0:
                    ev_label = f"All {item.posting_count} supporting postings"
                elif total_ids < item.posting_count:
                    ev_label = f"Showing {total_ids} of {item.posting_count} examples"
                else:
                    ev_label = f"All {item.posting_count} supporting postings"

                with st.expander(ev_label, expanded=False):
                    if item.evidence_refs:
                        for ref in item.evidence_refs:
                            st.markdown(f"- {ref}")
                    if item.supporting_posting_ids:
                        st.caption(f"All Supporting Posting IDs ({total_ids} of {item.posting_count}):")
                        st.code(", ".join(item.supporting_posting_ids), language=None)

    if sal.get("low_sample_caveat"):
        st.info(f"**Compensation Transparency Caveat:** {sanitize_markdown_currency(sal['low_sample_caveat'])}")

    # 4. Campaign Recommendations
    st.markdown('<div class="tms-section-label">Campaign Recommendations</div>', unsafe_allow_html=True)
    recs = brief.recommendations
    with st.container(border=True):
        rc1, rc2 = st.columns(2)
        with rc1:
            st.markdown('<div class="tms-rec-label">Suggested Job Title</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="tms-rec-value">{html.escape(recs.suggested_title)}</div>', unsafe_allow_html=True)

            st.markdown('<div class="tms-rec-label">Suggested Campaign Salary Band</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="tms-rec-value">{html.escape(sanitize_markdown_currency(recs.salary_band))}</div>',
                unsafe_allow_html=True,
            )
        with rc2:
            st.markdown('<div class="tms-rec-label">Observed Salary Statistics (P25–P75)</div>', unsafe_allow_html=True)
            st.write(sanitize_markdown_currency(recs.observed_salary_summary))

        st.markdown('<div class="tms-rec-label">Top Skills to Lead With</div>', unsafe_allow_html=True)
        pills_html = "".join(f'<span class="tms-skill-pill">{html.escape(sk)}</span>' for sk in recs.top_skills)
        st.markdown(
            f'<div style="display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.25rem 0 0.85rem 0;">{pills_html}</div>',
            unsafe_allow_html=True,
        )

        if recs.evidence_rationale:
            st.markdown('<div class="tms-rec-label">Evidence Rationale</div>', unsafe_allow_html=True)
            st.write(sanitize_markdown_currency(recs.evidence_rationale))

    # 5. Downloads
    brief_json = json.dumps(brief.model_dump(), indent=2, default=str)
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Brief (Markdown)",
            data=md_text,
            file_name="market_brief.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Download Brief (JSON)",
            data=brief_json,
            file_name="market_brief.json",
            mime="application/json",
            use_container_width=True,
        )

    # 6. Collapsed Audit, JSON & Debug Expanders
    rn = brief.run_notes
    with st.expander("Run Notes & Traceability", expanded=False):
        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Fetched (Raw)", rn.postings_fetched_raw)
        r2.metric("Deduplicated", rn.postings_deduplicated)
        r3.metric("Relevant", rn.postings_relevant)
        r4.metric("Excluded", rn.postings_excluded)
        r5.metric("Analysed", rn.postings_analysed)

        st.write(f"**Fetch Attempts:** {rn.fetch_attempts}")
        st.write(f"**Original Request:** {rn.original_role or brief.role} — {rn.original_location or brief.location}")
        st.write(f"**Confidence Thresholds:** {rn.confidence_thresholds}")

        if rn.questions_asked:
            st.write("**Clarifying Questions Asked:**")
            for q in rn.questions_asked:
                st.markdown(f"- {q}")
            st.write(f"**User Answers:** {rn.answers_given or 'None provided'}")
        else:
            st.write("**Clarifying Questions Asked:** None (request was unambiguous)")

        if rn.excluded_sample_reasons:
            st.write("**Sample Excluded Postings:**")
            for reason in rn.excluded_sample_reasons:
                st.markdown(f"- {reason}")

        if rn.assumptions:
            st.write("**Assumptions & Execution Log:**")
            for note in rn.assumptions:
                st.markdown(f"- {note}")

    with st.expander("View Raw Structured JSON", expanded=False):
        st.json(brief.model_dump())

    with st.expander("Developer / Debug Details", expanded=False):
        st.caption(f"Thread ID: `{st.session_state.thread_id}`")


# Session-state initialization (preserves MemorySaver + InMemoryStore + thread_id)
if "checkpointer" not in st.session_state:
    st.session_state.checkpointer = MemorySaver()
if "store" not in st.session_state:
    st.session_state.store = InMemoryStore()
if "graph" not in st.session_state:
    st.session_state.graph = build_graph(
        checkpointer=st.session_state.checkpointer,
        store=st.session_state.store,
    )
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None
if "final_result" not in st.session_state:
    st.session_state.final_result = None


# Header
st.markdown(
    """
    <div class="tms-header">
        <h1 class="tms-title">🧭 Talent Market Scout Agent</h1>
        <p class="tms-subtitle">
            Human-in-the-loop LangGraph agent turning a hiring request into an evidence-backed talent market brief.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Intake Form (two-column layout)
with st.form("hiring_request_form"):
    col1, col2 = st.columns(2, gap="large")
    with col1:
        role = st.text_input("Role *", placeholder="e.g., Data Analyst or Engineer")
        seniority = st.text_input("Seniority (optional)", placeholder="e.g., Mid-level, Senior")
        target_currency = st.text_input(
            "Target Currency (optional)",
            placeholder="e.g., USD, INR, GBP (saved across runs)",
        )
    with col2:
        location = st.text_input("Location *", placeholder="e.g., Bangalore or Texas")
        work_mode = st.selectbox("Work Mode", ["any", "remote", "hybrid", "on-site"])
        additional_context = st.text_input(
            "Additional Context (optional)",
            placeholder="e.g., Fintech domain, SQL + Python required",
        )

    st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)
    submitted = st.form_submit_button("Run Market Scout", type="primary")

if submitted:
    if not role.strip() or not location.strip():
        st.error("Please provide both a Role and a Location.")
    else:
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.pending_interrupt = None
        st.session_state.final_result = None

        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        initial_state = {
            "role": role.strip(),
            "location": location.strip(),
            "seniority": seniority.strip() or None,
            "work_mode": work_mode,
            "target_currency": target_currency.strip().upper() or None,
            "additional_context": additional_context.strip() or None,
        }

        with st.spinner("Evaluating request and scouting market..."):
            try:
                result = st.session_state.graph.invoke(initial_state, config=config)
                if "__interrupt__" in result and result["__interrupt__"]:
                    st.session_state.pending_interrupt = result["__interrupt__"][0].value
                else:
                    st.session_state.final_result = result
            except Exception as exc:
                st.error(f"Agent execution failed: {exc}")

if st.session_state.pending_interrupt is not None:
    payload = st.session_state.pending_interrupt
    st.warning("Clarification Needed — Execution Paused")
    st.write(f"**Reason:** {payload.get('reason', 'The request is ambiguous.')}")

    questions = payload.get("questions", [])
    answers: dict[str, str] = {}
    with st.form("clarification_form"):
        for idx, q in enumerate(questions, start=1):
            st.markdown(f"**Q{idx}. {q}**")
            answers[f"Q{idx}"] = st.text_input(
                f"Answer {idx}",
                key=f"ans_{idx}",
                label_visibility="collapsed",
                placeholder="Type your clarification...",
            )
        resume_clicked = st.form_submit_button("Resume Market Scout", type="primary")

    if resume_clicked:
        combined_answer = " | ".join(
            f"{q}: {answers.get(f'Q{i}', '').strip() or 'No preference'}"
            for i, q in enumerate(questions, start=1)
        )
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        with st.spinner("Resuming scout and fetching real job postings..."):
            try:
                result = st.session_state.graph.invoke(
                    Command(resume=combined_answer),
                    config=config,
                )
                st.session_state.pending_interrupt = None
                st.session_state.final_result = result
                st.rerun()
            except Exception as exc:
                st.error(f"Resume failed: {exc}")

if st.session_state.final_result is not None:
    res = st.session_state.final_result
    brief = res.get("market_brief")
    md_text = res.get("markdown_brief", "")
    if brief is not None:
        _render_dashboard(res, brief, md_text)
