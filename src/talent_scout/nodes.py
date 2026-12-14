"""LangGraph node implementations for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from talent_scout.analytics import (
    COUNTRY_CURRENCY,
    assign_confidence,
    build_evidence_refs,
    canonicalize_skill,
    compute_market_metrics,
    deduplicate_postings,
    filter_relevant_postings,
    format_brief_markdown,
    format_currency_amount,
    format_salary_band,
    normalize_adzuna_posting,
    sanitize_markdown_currency,
)
from talent_scout.config import get_settings
from talent_scout.llm import get_chat_model, invoke_structured_with_retry
from talent_scout.schemas import (
    BatchAnalysis,
    BriefDraft,
    ClarificationCheck,
    HiringOutlook,
    InsightItem,
    JobPosting,
    MarketBrief,
    Recommendations,
    RunNotes,
    SearchPlan,
)
from talent_scout.state import AgentState, BatchWorkerState
from talent_scout.tools.adzuna import search_adzuna_jobs

USER_PREFS_NAMESPACE = ("user_preferences",)


def intake_node(state: AgentState, *, store: BaseStore) -> dict[str, Any]:
    """Validate and normalize the initial hiring request into typed state."""
    role = (state.get("role") or "").strip()
    location = (state.get("location") or "").strip()
    target_currency = (state.get("target_currency") or "").strip().upper() or None

    notes: list[str] = []

    # Stretch goal: read/persist user currency preference via LangGraph Store
    if store is not None:
        pref_item = store.get(USER_PREFS_NAMESPACE, "default_user")
        if target_currency:
            store.put(USER_PREFS_NAMESPACE, "default_user", {"target_currency": target_currency})
        elif pref_item and isinstance(pref_item.value, dict):
            saved_curr = pref_item.value.get("target_currency")
            if saved_curr:
                target_currency = saved_curr
                notes.append(f"Loaded preferred currency '{target_currency}' from long-term memory.")

    notes.append(f"Intake received: role='{role}', location='{location}'.")

    return {
        "role": role,
        "location": location,
        "seniority": state.get("seniority"),
        "work_mode": state.get("work_mode") or "any",
        "target_currency": target_currency,
        "additional_context": state.get("additional_context"),
        "fetch_attempts": 0,
        "raw_postings": [],
        "postings": [],
        "raw_count": 0,
        "duplicates_removed": 0,
        "batches": [],
        "run_notes": notes,
    }


def clarify_node(state: AgentState) -> dict[str, Any]:
    """Detect whether the role or location is ambiguous and needs 1-3 clarifying questions."""
    role = state.get("role", "")
    location = state.get("location", "")
    seniority = state.get("seniority") or "unspecified"
    work_mode = state.get("work_mode") or "any"
    extra = state.get("additional_context") or "none"

    system_prompt = (
        "You are a senior talent market analyst. Evaluate whether a hiring request is specific enough "
        "to search a jobs API accurately, or if it is ambiguous.\n"
        "Rules:\n"
        "- A request is AMBIGUOUS if the role is a broad umbrella term (e.g., 'Engineer', 'Developer', "
        "'Manager', 'Consultant', 'Analyst' without specialization) OR if the location is a large state/country "
        "without specifying whether they want a specific city or statewide/remote (e.g., 'Texas', 'India', 'California').\n"
        "- A request is CLEAR if both role and location are reasonably specific (e.g., 'Data Analyst' in 'Bangalore', "
        "'Senior Backend Python Engineer' in 'Austin, TX').\n"
        "- If ambiguous, ask 1 to 3 concise, targeted clarifying questions. If clear, return is_ambiguous=false and empty questions."
    )
    user_prompt = (
        f"Role: {role}\n"
        f"Location: {location}\n"
        f"Seniority: {seniority}\n"
        f"Work mode: {work_mode}\n"
        f"Additional context: {extra}"
    )

    try:
        llm = get_chat_model(temperature=0.0)
        check = invoke_structured_with_retry(
            llm,
            ClarificationCheck,
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
        )
    except Exception as exc:
        # Graceful fallback if LLM fails
        generic_roles = {"engineer", "developer", "manager", "analyst", "consultant", "designer"}
        is_generic = role.lower().strip() in generic_roles
        check = ClarificationCheck(
            is_ambiguous=is_generic,
            reason=f"Fallback check (LLM error: {exc})",
            questions=[
                f"What specific specialization or domain for '{role}' are you hiring for?",
                f"Should the search cover all of '{location}' or a specific city/metro area?",
            ]
            if is_generic
            else [],
        )

    note = (
        f"Ambiguity check: ambiguous={check.is_ambiguous} ({check.reason})."
    )
    return {
        "is_ambiguous": check.is_ambiguous,
        "ambiguity_reason": check.reason,
        "clarifying_questions": check.questions,
        "run_notes": [note],
    }


def ask_user_node(state: AgentState) -> dict[str, Any]:
    """Pause graph execution with LangGraph interrupt() and resume with user answers."""
    questions = state.get("clarifying_questions") or [
        "Could you clarify the specific role specialization and target city?"
    ]
    reason = state.get("ambiguity_reason") or "The hiring request needs clarification."

    user_response = interrupt(
        {
            "reason": reason,
            "questions": questions,
            "role": state.get("role"),
            "location": state.get("location"),
        }
    )

    if isinstance(user_response, dict):
        answer_text = json.dumps(user_response, ensure_ascii=False)
    else:
        answer_text = str(user_response).strip()

    if not answer_text:
        answer_text = "No additional details provided; proceeding with broad search."

    return {
        "clarification_answers": answer_text,
        "run_notes": [
            f"Clarifying questions asked ({len(questions)}): {questions}",
            f"User clarification response: {answer_text}",
        ],
    }


def plan_search_node(state: AgentState) -> dict[str, Any]:
    """Draft a structured SearchPlan (title variants, location, country code, date range, target count)."""
    role = state.get("role", "")
    location = state.get("location", "")
    seniority = state.get("seniority") or ""
    work_mode = state.get("work_mode") or "any"
    answers = state.get("clarification_answers") or "None"

    system_prompt = (
        "You are a talent market researcher creating an Adzuna Jobs API search plan.\n"
        "Produce:\n"
        "- title_variants: 2 to 4 realistic job title strings (incorporating any user clarification).\n"
        "- location: clean city/region string for Adzuna 'where' parameter.\n"
        "- country_code: 2-letter Adzuna country code (e.g., 'in' for India/Bangalore, 'us' for US/Texas, 'gb' for UK).\n"
        "- date_range_days: 30 by default (or 60 for niche roles).\n"
        "- target_postings: 50 to 100.\n"
        "- rationale: 1 sentence explaining the plan."
    )
    user_prompt = (
        f"Role: {role}\n"
        f"Location: {location}\n"
        f"Seniority: {seniority}\n"
        f"Work mode: {work_mode}\n"
        f"User clarification answers: {answers}"
    )

    llm = get_chat_model(temperature=0.0)
    plan = invoke_structured_with_retry(
        llm,
        SearchPlan,
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
    )

    # Set default target_currency from country if user didn't specify one
    target_currency = state.get("target_currency") or COUNTRY_CURRENCY.get(plan.country_code, "USD")
    has_clarification = bool(state.get("clarification_answers"))
    clarified_role = plan.title_variants[0] if has_clarification and plan.title_variants else None
    clarified_location = plan.location if has_clarification and plan.location else None

    return {
        "search_plan": plan,
        "target_currency": target_currency,
        "clarified_role": clarified_role,
        "clarified_location": clarified_location,
        "run_notes": [
            f"Search plan created: titles={plan.title_variants}, location='{plan.location}' "
            f"({plan.country_code}), max_days_old={plan.date_range_days}, target={plan.target_postings}."
        ],
    }


def fetch_postings_node(state: AgentState) -> dict[str, Any]:
    """Let the LLM decide how to call the Adzuna @tool, then normalize and deduplicate postings."""
    plan = state.get("search_plan")
    if plan is None:
        return {"errors": ["Missing search_plan in fetch_postings_node."]}

    attempt = state.get("fetch_attempts", 0) + 1
    llm = get_chat_model(temperature=0.0).bind_tools([search_adzuna_jobs])

    system_prompt = (
        "You are a talent market scout. Use the `search_adzuna_jobs` tool to gather real job postings "
        "for the search plan below.\n"
        "Guidelines:\n"
        "- Call `search_adzuna_jobs` for the title variants and location in the plan.\n"
        "- Use results_per_page=50 to gather sufficient postings efficiently.\n"
        "- You may make multiple tool calls (up to 4) across title variants or pages.\n"
        "- Once you have gathered enough postings or received tool results, respond with a brief summary."
    )
    user_prompt = (
        f"Attempt #{attempt}\n"
        f"Title variants: {plan.title_variants}\n"
        f"Location: {plan.location}\n"
        f"Country code: {plan.country_code}\n"
        f"Max days old: {plan.date_range_days}\n"
        f"Target postings: {plan.target_postings}"
    )

    messages: list[Any] = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    existing_raw = list(state.get("raw_postings") or [])
    new_raw: list[dict[str, Any]] = []
    errors: list[str] = []

    # Bounded tool-calling loop (max 3 rounds of LLM <-> tool)
    for _ in range(3):
        ai_msg = llm.invoke(messages)
        messages.append(ai_msg)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            break

        for tc in tool_calls[:5]:
            tool_args = tc.get("args") or {}
            tool_result_str = search_adzuna_jobs.invoke(tool_args)
            messages.append(
                ToolMessage(content=tool_result_str, tool_call_id=tc.get("id", "call_0"))
            )
            try:
                parsed = json.loads(tool_result_str)
                if not parsed.get("ok"):
                    errors.append(parsed.get("error") or "Adzuna tool returned error.")
                else:
                    query_label = f"{tool_args.get('what', '')} @ {tool_args.get('where', '')}"
                    for item in parsed.get("results", []):
                        item_copy = dict(item)
                        item_copy["_source_query"] = query_label
                        new_raw.append(item_copy)
            except ValueError as exc:
                errors.append(f"Failed to parse tool JSON: {exc}")

    combined_raw = existing_raw + new_raw
    normalized: list[JobPosting] = [
        normalize_adzuna_posting(
            raw,
            source_query=raw.get("_source_query", ""),
            country_code=plan.country_code,
        )
        for raw in combined_raw
    ]
    unique_postings, duplicates_removed = deduplicate_postings(normalized)
    effective_role = state.get("clarified_role") or state.get("role") or ""
    relevant_postings, excluded_reasons = filter_relevant_postings(
        unique_postings,
        target_role=effective_role,
        target_location=plan.location,
        search_titles=plan.title_variants,
    )

    notes = [
        f"Fetch attempt #{attempt}: fetched {len(new_raw)} raw postings "
        f"(total raw={len(combined_raw)}, unique={len(unique_postings)}, dupes removed={duplicates_removed}, "
        f"relevant={len(relevant_postings)}, excluded={len(excluded_reasons)})."
    ]

    result: dict[str, Any] = {
        "fetch_attempts": attempt,
        "raw_postings": combined_raw,
        "postings": relevant_postings,
        "raw_count": len(combined_raw),
        "duplicates_removed": duplicates_removed,
        "deduped_count": len(unique_postings),
        "excluded_count": len(excluded_reasons),
        "excluded_reasons": excluded_reasons[:10],
        "run_notes": notes,
    }
    if errors:
        result["errors"] = errors
    return result


def broaden_search_node(state: AgentState) -> dict[str, Any]:
    """Broaden the SearchPlan when too few postings are returned (max 2 retries)."""
    plan = state.get("search_plan")
    if plan is None:
        return {}

    new_days = min(plan.date_range_days * 2, 180)
    broadened_titles = list(plan.title_variants)

    # Add a broader root title if not already present
    base_role = (state.get("role") or "").strip()
    if base_role and base_role not in broadened_titles:
        broadened_titles.append(base_role)

    # Strip common seniority prefixes to widen recall
    for prefix in ("Senior ", "Sr. ", "Lead ", "Principal ", "Staff ", "Junior "):
        for t in list(broadened_titles):
            if t.startswith(prefix):
                stripped = t[len(prefix) :].strip()
                if stripped and stripped not in broadened_titles:
                    broadened_titles.append(stripped)

    # On second retry, relax city-level location to broader region/country if comma-separated
    new_location = plan.location
    if state.get("fetch_attempts", 1) >= 2 and "," in new_location:
        new_location = new_location.split(",")[-1].strip()

    updated_plan = plan.model_copy(
        update={
            "title_variants": broadened_titles[:5],
            "location": new_location,
            "date_range_days": new_days,
            "rationale": f"Broadened search: days={new_days}, location='{new_location}', titles={broadened_titles[:5]}",
        }
    )

    return {
        "search_plan": updated_plan,
        "run_notes": [
            f"Too few postings ({len(state.get('postings') or [])}). Broadening search: "
            f"max_days_old={new_days}, location='{new_location}', titles={updated_plan.title_variants}."
        ],
    }


def prepare_batches_node(state: AgentState) -> dict[str, Any]:
    """Split postings into batches of <= 200 for context-window-safe LLM analysis."""
    settings = get_settings()
    batch_size = settings.batch_size
    postings = state.get("postings") or []

    batches: list[list[dict[str, Any]]] = []
    for i in range(0, len(postings), batch_size):
        chunk = postings[i : i + batch_size]
        batches.append(
            [
                {
                    "id": p.id or f"idx_{i + j}",
                    "title": p.title,
                    "company": p.company,
                    "location": p.location,
                    "description": p.description[:600],
                }
                for j, p in enumerate(chunk)
            ]
        )

    return {
        "batches": batches,
        "run_notes": [f"Prepared {len(batches)} batch(es) (batch_size={batch_size}) for {len(postings)} postings."],
    }


def analyze_batch_node(state: BatchWorkerState) -> dict[str, Any]:
    """Analyze a single batch of up to 200 postings to extract per-posting skills and themes."""
    batch_idx = state["batch_index"]
    batch_postings = state["batch_postings"]

    system_prompt = (
        "You are a talent market analyst extracting technical and domain skills from job postings.\n"
        "For EACH posting in the input list, extract the explicit skills/tools/technologies mentioned "
        "in its title or description.\n"
        "Rules:\n"
        "- Merge obvious variants (e.g., use 'PostgreSQL' for Postgres, 'Python' for Py).\n"
        "- List each skill at most once per posting.\n"
        "- Do not invent skills not present in the posting.\n"
        "- Also list 2-4 notable hiring themes observed in this batch."
    )
    user_prompt = (
        f"Batch #{batch_idx} ({len(batch_postings)} postings):\n"
        f"{json.dumps(batch_postings, ensure_ascii=False)}"
    )

    try:
        llm = get_chat_model(temperature=0.0)
        analysis = invoke_structured_with_retry(
            llm,
            BatchAnalysis,
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
        )
        analysis.batch_index = batch_idx
        analysis.posting_count = len(batch_postings)
    except Exception as exc:
        analysis = BatchAnalysis(
            batch_index=batch_idx,
            posting_count=len(batch_postings),
            posting_skills=[],
            notable_themes=[f"Batch {batch_idx} LLM extraction failed: {exc}"],
        )

    return {"batch_analyses": [analysis]}


def _sync_date_window_mentions(text: str, metrics: dict[str, Any]) -> str:
    """Ensure any 7-day or 30-day posting count mentions match metrics_snapshot exactly."""
    r7 = metrics.get("recent_7d_count", 0)
    r30 = metrics.get("recent_30d_count", 0)
    updated = re.sub(
        r"\b\d+\s+(?:postings?|roles?|listings?)\s+(?:in|over|during|from|recorded\s+in|added\s+in|published\s+in)\s+the\s+(?:last|recent|past)\s+30[\s-]days?\b",
        f"{r30} postings in the last 30 days",
        text,
        flags=re.IGNORECASE,
    )
    updated = re.sub(
        r"\b\d+\s+(?:postings?|roles?|listings?)\s+(?:in|over|during|from|recorded\s+in|added\s+in|published\s+in)\s+the\s+(?:last|recent|past)\s+7[\s-]days?\b",
        f"{r7} postings in the last 7 days",
        updated,
        flags=re.IGNORECASE,
    )
    return updated


def _calibrate_and_trace_insights(
    insights: list[InsightItem],
    postings: list[JobPosting],
    metrics: dict[str, Any],
) -> list[InsightItem]:
    """Deterministically calibrate confidence tags, align counts with text, and attach real IDs."""
    total = metrics["total_postings"]
    postings_by_id = {(p.id or f"idx_{idx}"): p for idx, p in enumerate(postings)}
    evidence_ids = metrics.get("evidence_ids") or {}
    skill_id_map: dict[str, list[str]] = evidence_ids.get("skills") or {}
    top_skills = metrics.get("top_skills") or []

    calibrated: list[InsightItem] = []
    seen_emitted_skills: set[str] = set()
    for item in insights:
        finding = item.finding
        if item.category == "Demand & Volume":
            finding_l = finding.lower()
            is_7d_only = (
                bool(re.search(r"\b7[\s-]*days?\b|\b7d\b", finding_l))
                and "total" not in finding_l
                and not re.search(r"\b30[\s-]*days?\b|\b30d\b", finding_l)
            )
            is_30d_only = (
                bool(re.search(r"\b30[\s-]*days?\b|\b30d\b", finding_l))
                and "total" not in finding_l
            )
            if is_7d_only:
                ids = list(evidence_ids.get("recent_7d") or [])
                count = len(ids)
            elif is_30d_only:
                ids = list(evidence_ids.get("recent_30d") or [])
                count = len(ids)
            else:
                ids = list(evidence_ids.get("demand") or [])
                count = total
            finding = _sync_date_window_mentions(finding, metrics)
            conf = assign_confidence(count, total_postings=total, category="Demand & Volume")
        elif item.category == "Compensation":
            ids = list(evidence_ids.get("compensation") or [])
            count = metrics["salary"]["disclosed_count"]
            conf = assign_confidence(
                count, is_salary=True, total_postings=total, category="Compensation"
            )
        elif item.category == "Skills":
            finding_lower = finding.lower()
            matched_skills: list[tuple[int, dict[str, Any]]] = []
            seen_skill_names: set[str] = set()
            for s in top_skills:
                skill_l = s["skill"].lower()
                m = (
                    re.search(rf"\b{re.escape(skill_l)}\b", finding_lower)
                    if skill_l.isalnum()
                    else None
                )
                pos = m.start() if m else finding_lower.find(skill_l)
                if pos != -1 and s["skill"] not in seen_skill_names:
                    seen_skill_names.add(s["skill"])
                    matched_skills.append((pos, s))

            matched_skills.sort(key=lambda x: x[0])

            # If the LLM combined multiple skills into one insight, split into independent
            # per-skill insights so each skill has its own exact count, confidence, and IDs.
            if len(matched_skills) > 1:
                for _, sk in matched_skills:
                    sk_name = sk["skill"]
                    if sk_name in seen_emitted_skills:
                        continue
                    seen_emitted_skills.add(sk_name)
                    sk_ids = list(skill_id_map.get(sk_name, []))
                    sk_count = len(sk_ids)
                    sk_pct = sk["pct"]
                    sk_conf = assign_confidence(sk_count, total_postings=total, category="Skills")
                    calibrated.append(
                        InsightItem(
                            category="Skills",
                            finding=(
                                f"{sk_name} is requested in {sk_count} of {total} "
                                f"postings ({sk_pct}% coverage)."
                            ),
                            confidence=sk_conf,
                            posting_count=sk_count,
                            supporting_posting_ids=sk_ids,
                            evidence_refs=build_evidence_refs(postings_by_id, sk_ids, limit=5),
                        )
                    )
                continue

            primary_skill = matched_skills[0][1] if matched_skills else (top_skills[0] if top_skills else None)

            if primary_skill is not None:
                skill_name = primary_skill["skill"]
                if skill_name in seen_emitted_skills:
                    continue
                seen_emitted_skills.add(skill_name)
                ids = list(skill_id_map.get(skill_name, []))
                count = len(ids)
                pct = primary_skill["pct"]
                if re.search(r"\b\d+\s+postings?\b", finding, flags=re.IGNORECASE):
                    finding = re.sub(
                        r"\b\d+\s+postings?\b",
                        f"{count} posting{'s' if count != 1 else ''}",
                        finding,
                        count=1,
                        flags=re.IGNORECASE,
                    )
                else:
                    finding = f"{finding.rstrip('.')} ({skill_name}: {count} of {total} postings, {pct}%)."
            else:
                ids = []
                count = 0
            conf = assign_confidence(count, total_postings=total, category="Skills")
        else:
            ids = list(evidence_ids.get("demand") or [])
            count = min(item.posting_count, total) if item.posting_count > 0 else total
            conf = assign_confidence(count, total_postings=total, category="Market Dynamics")

        calibrated.append(
            item.model_copy(
                update={
                    "finding": finding,
                    "posting_count": count,
                    "confidence": conf,
                    "supporting_posting_ids": ids,
                    "evidence_refs": build_evidence_refs(postings_by_id, ids, limit=5),
                }
            )
        )
    return calibrated


def _format_observed_salary(metrics: dict[str, Any]) -> str:
    """Format exact observed salary statistics with sample size, disclosure %, currency, and period."""
    sal = metrics["salary"]
    total = metrics["total_postings"]
    disclosed = sal["disclosed_count"]
    pct = sal["disclosure_pct"]
    currency = sal["currency"]
    period = sal["period"]

    if disclosed == 0 or sal["median"] is None:
        return f"0 of {total} postings disclosed salary (0.0% disclosure); no observed {currency} {period} stats."

    summary = (
        f"Median {format_currency_amount(sal['median'], currency)} ({period}), "
        f"P25–P75 {format_salary_band(sal['p25'], sal['p75'], currency, period)} "
        f"from {disclosed} of {total} postings ({pct}% disclosure)"
    )
    if sal.get("low_sample_caveat"):
        summary += f" — {sal['low_sample_caveat']}"
    return summary


def _enrich_recommendations(
    recs: Recommendations,
    metrics: dict[str, Any],
) -> Recommendations:
    """Ensure recommendations separate observed salary stats from campaign band and cite evidence."""
    sal = metrics["salary"]
    observed_summary = _format_observed_salary(metrics)
    top_skills_list = metrics.get("top_skills") or []
    top_employers = metrics.get("top_employers") or []

    if sal["disclosed_count"] == 0 or sal["median"] is None:
        salary_band = "Insufficient disclosed salary data — benchmark manually before campaign launch"
    else:
        # Use clean ISO currency formatting (never raw '$... - $...' that breaks Markdown)
        sanitized_llm_band = sanitize_markdown_currency(recs.salary_band)
        if not sanitized_llm_band or "$" in sanitized_llm_band:
            salary_band = format_salary_band(sal["p25"], sal["p75"], sal["currency"], sal["period"])
        else:
            salary_band = sanitized_llm_band

    # Filter recommended skills to ONLY those with supporting evidence in metrics["top_skills"]
    # and format each with exact frequency count + coverage percentage.
    total = metrics["total_postings"]
    skill_lookup = {s["skill"].lower(): s for s in top_skills_list}
    verified_skills: list[str] = []
    seen_canon: set[str] = set()

    for raw_sk in recs.top_skills:
        base_name = raw_sk.split("(", 1)[0].strip()
        canon = canonicalize_skill(base_name)
        match = skill_lookup.get(canon.lower())
        if match and match["skill"] not in seen_canon and match["count"] > 0:
            seen_canon.add(match["skill"])
            verified_skills.append(f"{match['skill']} ({match['count']}/{total}, {match['pct']}%)")

    if not verified_skills:
        for s in top_skills_list[:5]:
            if s["count"] > 0:
                verified_skills.append(f"{s['skill']} ({s['count']}/{total}, {s['pct']}%)")
    if not verified_skills:
        verified_skills = ["No verified skill frequencies extracted"]

    skill_ev = (
        ", ".join(f"{s['skill']} ({s['count']}/{total}, {s['pct']}%)" for s in top_skills_list[:4])
        or "No skill frequencies extracted"
    )
    emp_ev = (
        ", ".join(f"{e['company']} ({e['count']})" for e in top_employers[:3])
        or "No named employers"
    )
    rationale = sanitize_markdown_currency(recs.evidence_rationale.strip())
    if not rationale:
        rationale = (
            f"Based on {total} relevant postings. "
            f"Compensation derived from {sal['disclosed_count']} disclosed postings ({sal['disclosure_pct']}%). "
            f"Top skill frequencies (once per posting): {skill_ev}. "
            f"Leading employers: {emp_ev}."
        )

    return recs.model_copy(
        update={
            "observed_salary_summary": observed_summary,
            "salary_band": salary_band,
            "top_skills": verified_skills,
            "evidence_rationale": rationale,
        }
    )


def _calibrate_hiring_outlook(
    outlook: HiringOutlook,
    metrics: dict[str, Any],
) -> HiringOutlook:
    """Ground hiring outlook in observed employer posting activity and distinguish it from candidate supply."""
    signals = metrics.get("outlook_signals") or {}
    observed_summary = signals.get("observed_summary", "")
    suggested_rating = signals.get("suggested_rating", outlook.rating)

    reason = sanitize_markdown_currency(outlook.reason.strip())
    reason_lower = reason.lower()
    # Reject salary-disclosure fallacies or unqualified candidate-scarcity claims
    invalid_disclosure_inference = (
        "disclosure" in reason_lower or "transparency" in reason_lower
    ) and ("competitive" in reason_lower or "offer" in reason_lower)
    unobserved_supply_claim = (
        "candidate competition" in reason_lower or "talent scarcity" in reason_lower
    ) and "not directly observed" not in reason_lower

    if invalid_disclosure_inference or unobserved_supply_claim or not reason:
        reason = (
            f"Reflects observed employer posting activity: {metrics['total_postings']} relevant postings "
            f"across {signals.get('distinct_employers', 0)} hiring employers "
            f"({metrics['recent_7d_count']} posted in last 7d); "
            "candidate competition and talent scarcity are not directly observable from postings."
        )
        rating = suggested_rating
    else:
        rating = suggested_rating

    return HiringOutlook(
        rating=rating,
        reason=reason,
        observed_signals=observed_summary,
    )


def synthesize_brief_node(state: AgentState) -> dict[str, Any]:
    """Merge deterministic metrics + batch analyses into the final JSON & Markdown MarketBrief."""
    postings = state.get("postings") or []
    batch_analyses = state.get("batch_analyses") or []
    target_currency = state.get("target_currency") or "USD"
    orig_role = state.get("role") or ""
    orig_location = state.get("location") or ""
    display_role = state.get("clarified_role") or orig_role
    display_location = state.get("clarified_location") or orig_location

    metrics = compute_market_metrics(postings, batch_analyses, target_currency=target_currency)
    themes = [t for b in batch_analyses for t in b.notable_themes]

    run_notes = RunNotes(
        original_role=orig_role,
        original_location=orig_location,
        clarified_role=state.get("clarified_role"),
        clarified_location=state.get("clarified_location"),
        questions_asked=state.get("clarifying_questions") or [],
        answers_given=state.get("clarification_answers"),
        postings_fetched_raw=state.get("raw_count", len(postings)),
        postings_deduplicated=state.get("deduped_count", len(postings)),
        postings_relevant=len(postings),
        postings_excluded=state.get("excluded_count", 0),
        excluded_sample_reasons=list(state.get("excluded_reasons") or []),
        postings_analysed=len(postings),
        fetch_attempts=state.get("fetch_attempts", 1),
        assumptions=list(state.get("run_notes") or [])
        + [
            f"Date windows (deduplicated relevant set): total={metrics['total_postings']}, "
            f"last_7d={metrics['recent_7d_count']}, last_30d={metrics['recent_30d_count']}."
        ]
        + list(state.get("errors") or []),
    )

    # Graceful handling when 0 postings were retrieved (niche market or API failure)
    if len(postings) == 0:
        brief = MarketBrief(
            role=display_role,
            location=display_location,
            summary=(
                f"No active relevant job postings were retrieved for '{display_role}' in '{display_location}' after "
                f"{run_notes.fetch_attempts} search attempt(s). "
                "This may indicate an ultra-niche market, overly narrow filters, or an upstream API issue."
            ),
            insights=[
                InsightItem(
                    category="Demand & Volume",
                    finding="0 deduplicated postings found across all search attempts.",
                    confidence="Low",
                    posting_count=0,
                ),
                InsightItem(
                    category="Compensation",
                    finding="Insufficient data to compute salary median or middle 50% range.",
                    confidence="Low",
                    posting_count=0,
                ),
                InsightItem(
                    category="Skills",
                    finding="No postings available to extract skill frequencies.",
                    confidence="Low",
                    posting_count=0,
                ),
            ],
            recommendations=Recommendations(
                suggested_title=role,
                salary_band="Insufficient market data — benchmark manually",
                top_skills=["N/A"],
            ),
            hiring_outlook=HiringOutlook(
                rating="Hard to fill",
                reason="Zero active postings found; market supply/demand data is unavailable or ultra-niche.",
            ),
            run_notes=run_notes,
            metrics_snapshot=metrics,
        )
        return {
            "aggregated_metrics": metrics,
            "market_brief": brief,
            "markdown_brief": format_brief_markdown(brief),
        }

    system_prompt = (
        "You are a senior Joveo Customer Success strategist writing a client-ready Talent Market Brief.\n"
        "CRITICAL RULES:\n"
        "1. Every number in your brief MUST come directly from the provided metrics_snapshot.\n"
        "2. Do NOT invent salary figures, employer names, or skill counts.\n"
        "3. Summary must be 2-3 sentences.\n"
        "4. Include 3-6 Insights across Demand & Volume, Compensation, and Skills. "
        "Each insight MUST include the exact posting_count and confidence tag from the metrics.\n"
        "5. In Recommendations, distinguish observed_salary_summary (raw stats + disclosure %) from "
        "salary_band (suggested campaign band), and explain the evidence in evidence_rationale.\n"
        "6. Hiring outlook MUST be exactly one of: 'Favourable', 'Competitive', or 'Hard to fill', with a one-line reason.\n"
        "7. If compensation disclosure is 0% or low-sample, state that caveat clearly rather than guessing."
    )
    user_prompt = (
        f"Role: {display_role} (original request: {orig_role})\n"
        f"Location: {display_location} (original request: {orig_location})\n"
        f"Clarification Q&A: {run_notes.questions_asked} -> {run_notes.answers_given}\n"
        f"Observed batch themes: {themes[:10]}\n"
        f"Exact computed metrics_snapshot:\n{json.dumps(metrics, indent=2)}"
    )

    try:
        llm = get_chat_model(temperature=0.0)
        draft = invoke_structured_with_retry(
            llm,
            BriefDraft,
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
        )
    except Exception:
        # Deterministic fallback brief if LLM synthesis fails
        sal = metrics["salary"]
        sal_str = format_salary_band(sal["p25"], sal["p75"], sal["currency"], sal["period"])
        top_skill_names = [s["skill"] for s in metrics["top_skills"][:5]] or ["Not extracted"]
        top_skill_count = metrics["top_skills"][0]["count"] if metrics["top_skills"] else 0
        draft = BriefDraft(
            summary=(
                f"Analysed {metrics['total_postings']} relevant postings for {display_role} in {display_location}. "
                f"Compensation was disclosed in {sal['disclosed_count']} of {metrics['total_postings']} "
                f"postings ({sal['disclosure_pct']}%)."
            ),
            insights=[
                InsightItem(
                    category="Demand & Volume",
                    finding=f"{metrics['total_postings']} active postings found ({metrics['recent_7d_count']} in last 7 days).",
                    confidence=metrics["confidence"]["demand"],
                    posting_count=metrics["total_postings"],
                ),
                InsightItem(
                    category="Compensation",
                    finding=_format_observed_salary(metrics),
                    confidence=metrics["confidence"]["compensation"],
                    posting_count=sal["disclosed_count"],
                ),
                InsightItem(
                    category="Skills",
                    finding=f"Top requested skills: {', '.join(top_skill_names)}.",
                    confidence=metrics["confidence"]["skills"],
                    posting_count=top_skill_count,
                ),
            ],
            recommendations=Recommendations(
                suggested_title=display_role,
                observed_salary_summary=_format_observed_salary(metrics),
                salary_band=sal_str,
                top_skills=top_skill_names,
            ),
            hiring_outlook=HiringOutlook(
                rating="Competitive" if metrics["total_postings"] >= 15 else "Hard to fill",
                reason="Derived from active posting volume and salary disclosure rate.",
            ),
        )

    calibrated_insights = _calibrate_and_trace_insights(draft.insights, postings, metrics)
    enriched_recs = _enrich_recommendations(draft.recommendations, metrics)
    calibrated_outlook = _calibrate_hiring_outlook(draft.hiring_outlook, metrics)

    brief = MarketBrief(
        role=display_role,
        location=display_location,
        summary=_sync_date_window_mentions(draft.summary, metrics),
        insights=calibrated_insights,
        recommendations=enriched_recs,
        hiring_outlook=calibrated_outlook,
        run_notes=run_notes,
        metrics_snapshot=metrics,
    )

    return {
        "aggregated_metrics": metrics,
        "market_brief": brief,
        "markdown_brief": format_brief_markdown(brief),
    }
