"""Graph nodes + routing functions. Decisions (clarify? enough postings?) live in routers, not inside nodes."""
import json
import math
import os
import re

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from . import llm, stats as st
from .render import to_markdown
from .schemas import (BatchAnalysis, BriefDraft, ClarifyDecision, HiringOutlook, Insight, MarketBrief, QA,
                      Recommendations, RunNotes, SalaryBand, SearchPlan)
from .tools import search_jobs

MIN_POSTINGS = int(os.getenv("MIN_POSTINGS", 15))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", 2))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 50))
MAX_ANALYSE = int(os.getenv("MAX_ANALYSE", 600))
MAX_CLARIFY_ROUNDS = 2
MAX_TOOL_ROUNDS, MAX_TOOL_CALLS = 4, 12


# ───────────────────────── Step 1: intake ─────────────────────────
def intake(state, *, store: BaseStore):
    details = dict(state.get("details") or {})
    notes = []
    if not details.get("currency"):                      # long-term memory (Store) – bonus
        item = store.get(("prefs", "default"), "currency")
        if item:
            details["currency"] = item.value["value"]
            notes.append(f"Used remembered currency preference: {details['currency']}.")
    return {"role": (state.get("role") or "").strip(), "location": (state.get("location") or "").strip(),
            "details": details, "retries": 0, "clarify_rounds": 0, "assumptions": notes}


# ───────────────────────── Step 2: clarify (HITL) ─────────────────────────
def check_clarity(state):
    rounds = state.get("clarify_rounds", 0)
    missing = [f for f in ("role", "location") if not state.get(f)]
    if missing:
        d = ClarifyDecision(is_clear=False, questions=[f"What {m} should I research?" for m in missing],
                            reason="missing required field")
    else:
        qa = "\n".join(f"Q: {c['question']}\nA: {c['answer']}" for c in state.get("clarifications", [])) or "none"
        d = llm.call_structured(ClarifyDecision, [
            SystemMessage(content=(
                "You triage hiring requests for a job-market research agent. A request is CLEAR only if the role maps to "
                "one occupation family (e.g. 'Engineer' is NOT clear: software/civil/mechanical?) and the location "
                "resolves to a country plus a city or region (e.g. 'Texas' alone is broad: whole state or a city? "
                "a state is acceptable if the user clearly wants it). Treat vague answers ('any', 'whatever', 'idk') "
                "as still unclear for that point, then ask ONE sharper question with concrete options. "
                "Ask ALL the questions you need in ONE round (at most 3 short questions), never one at a time. "
                "If clear, return no questions.")),
            HumanMessage(content=f"Role: {state['role']}\nLocation: {state['location']}\n"
                                 f"Details: {json.dumps(state.get('details', {}))}\nPrevious Q&A:\n{qa}")])

    # Round cap: if still unclear after the user answered MAX_CLARIFY_ROUNDS times, stop asking and proceed.
    if not d.is_clear and d.questions and rounds >= MAX_CLARIFY_ROUNDS:
        return {"clarity": {"is_clear": True, "questions": [], "reason": "round cap"}, "questions": [],
                "assumptions": [f"Request still ambiguous after {rounds} clarification rounds; proceeded with best-guess interpretation."]}
    return {"clarity": d.model_dump(), "questions": d.questions[:3]}

# ───────────────────────── Step 3: plan + gather ─────────────────────────
def plan_search(state):
    qa = "\n".join(f"Q: {c['question']}\nA: {c['answer']}" for c in state.get("clarifications", [])) or "none"
    plan = llm.call_structured(SearchPlan, [
        SystemMessage(content=(
            "Create a job-postings search plan. Use an Adzuna country code (in, us, gb, au, ca, de, fr, nl, it, at, es, "
            "sg, nz, pl, za, br, mx, ch). If the country is unsupported pick the closest and record that as an assumption. "
            "Give 1-4 realistic title variants. Default max_days_old=30, target_postings=100. "
            "Set 'role' to the specific job title and 'location' to the specific place AFTER applying the clarifications. "
            "Record every interpretation you had to guess in 'assumptions'.")),
        HumanMessage(content=f"Role: {state['role']}\nLocation: {state['location']}\n"
                             f"Details: {json.dumps(state.get('details', {}))}\nClarifications:\n{qa}")])
    return {"plan": plan.model_dump(), "assumptions": plan.assumptions}


def approve_plan(state):
    """Optional 2nd pause: user approves or edits the plan before any API call."""
    if not state.get("require_plan_approval"):
        return {}
    resp = interrupt({"type": "approve_plan", "plan": state["plan"]})
    if isinstance(resp, dict):                                   # edits, validated by the schema
        plan = SearchPlan(**{**state["plan"], **resp}).model_dump()
        return {"plan": plan, "assumptions": ["User edited the search plan before fetching."]}
    return {}


FETCH_SYS = ("You gather job postings with the search_jobs tool. Call it for the title variants in the plan "
             "(one call per variant, add page=2 if the first page is full and more are needed). Use the plan's "
             "country, location and max_days_old. Stop calling tools once you likely have the target number of postings "
             "or after errors repeat. Do not invent data.")


def fetch_postings(state):
    plan = state["plan"]
    model = llm.get_tool_model([search_jobs])
    msgs = [SystemMessage(content=FETCH_SYS),
            HumanMessage(content=f"Plan: {json.dumps(plan)}\nPostings already collected: {len(state.get('postings', []))}")]
    collected, errors, calls = [], [], 0
    for _ in range(MAX_TOOL_ROUNDS):
        try:
            ai = model.invoke(msgs)
        except Exception as e:
            errors.append(f"model tool-call error:{e}")
            break
        msgs.append(ai)
        if not ai.tool_calls:
            break
        for tc in ai.tool_calls:
            args = {"country": plan["country"], "where": plan["location"], "max_days_old": plan["max_days_old"], **tc["args"]}
            if calls >= MAX_TOOL_CALLS:
                res = {"results": [], "total_available": 0, "error": "tool-call budget exhausted"}
            else:
                calls += 1
                res = search_jobs.invoke(args)
            collected += res["results"]
            if res.get("error"):
                errors.append(f"{args.get('what')}: {res['error']}")
            msgs.append(ToolMessage(tool_call_id=tc["id"], content=json.dumps(
                {"returned": len(res["results"]), "total_available": res["total_available"], "error": res.get("error")})))
        if len(collected) >= plan["target_postings"]:
            break
    if calls == 0:                                               # model made no tool call: deterministic fallback
        for t in plan["titles"][:3]:
            res = search_jobs.invoke({"what": t, "where": plan["location"], "country": plan["country"],
                                      "max_days_old": plan["max_days_old"]})
            collected += res["results"]
            if res.get("error"):
                errors.append(f"{t}: {res['error']}")
    return {"new_postings": collected, "api_errors": errors}


def _key(p):
    return re.sub(r"\W+", "", f"{p['title']}|{p['company']}|{p['location']}".lower())


def _relevant(title: str, variants: list[str]) -> bool:
    toks = set(re.findall(r"[a-z0-9+#.]+", title.lower()))
    for v in variants:
        vt = [t for t in re.findall(r"[a-z0-9+#.]+", v.lower()) if t not in {"and", "of", "the", "senior", "junior", "sr", "jr"}]
        if vt and sum(t in toks for t in vt) >= math.ceil(0.6 * len(vt)):
            return True
    return False


def dedupe_filter(state):
    seen_id, seen_key, merged = set(), set(), []
    for p in state.get("postings", []) + state.get("new_postings", []):
        if p["id"] in seen_id or _key(p) in seen_key:
            continue
        seen_id.add(p["id"]); seen_key.add(_key(p))
        merged.append({**p, "relevant": _relevant(p["title"], state["plan"]["titles"])})
    return {"postings": merged, "new_postings": []}


def route_after_fetch(state):
    """Routing decision #2: enough postings? else broaden (max 2). Otherwise fan out batches with Send."""
    rel = [p for p in state["postings"] if p["relevant"]]
    if len(rel) < MIN_POSTINGS and state.get("retries", 0) < MAX_RETRIES:
        return "broaden"
    if not rel:
        return "write_brief"
    rel.sort(key=lambda p: p["created"], reverse=True)
    rel = rel[:MAX_ANALYSE]
    batches = [rel[i:i + BATCH_SIZE] for i in range(0, len(rel), BATCH_SIZE)]
    return [Send("analyse_batch", {"batch": b, "batch_idx": i, "role": state["role"]}) for i, b in enumerate(batches)]


def broaden(state):
    n = sum(p["relevant"] for p in state["postings"])
    plan = llm.call_structured(SearchPlan, [
        SystemMessage(content=(
            f"The previous search found only {n} relevant postings (need {MIN_POSTINGS}). Broaden ONE or TWO things, "
            "in this order of preference: add broader/synonym titles, extend max_days_old (to 60 then 90), widen the "
            "location (city -> region/state). Keep the same country and the SAME occupation. Put what you changed in "
            "'assumptions' as one short sentence starting with 'Broadened:'.")),
        HumanMessage(content=f"Previous plan: {json.dumps(state['plan'])}")])
    return {"plan": plan.model_dump(), "retries": state.get("retries", 0) + 1,
            "assumptions": [a for a in plan.assumptions if a.startswith("Broadened")] or ["Broadened search parameters."]}


# ───────────────────────── Step 4: analyse (parallel batches) ─────────────────────────
def analyse_batch(payload: dict):
    batch = payload["batch"]
    items = [{"id": p["id"], "title": p["title"], "company": p["company"], "text": p["description"][:600]} for p in batch]
    try:
        out = llm.call_structured(BatchAnalysis, [
            SystemMessage(content=(
                "For EACH posting return: is_relevant (is it truly a posting for the target role?), skills (distinct hard "
                "skills, tools, languages, certifications explicitly present in the text; canonical names such as "
                "'PostgreSQL' not 'Postgres'; no soft skills; no duplicates), and seniority. Use ONLY the given text; "
                "if the text names no skills return an empty list. Return every id exactly once.")),
            HumanMessage(content=f"Target role: {payload['role']}\nPostings:\n{json.dumps(items)}")])
        valid = {p["id"] for p in batch}
        return {"batch_results": [i.model_dump() for i in out.postings if i.id in valid]}
    except Exception as e:                                       # one bad batch must not kill the run
        return {"batch_results": [], "warnings": [f"Batch {payload['batch_idx']} failed analysis ({e}); skills coverage reduced."]}


def merge_stats(state):
    analysis = {r["id"]: r for r in state.get("batch_results", [])}
    return {"stats": st.compute_stats(state["postings"], analysis, state["plan"]["country"])}


# ───────────────────────── Step 5: brief ─────────────────────────
def _no_data_brief(state) -> dict:
    return {"relevant_postings": 0, "total_after_dedupe": len(state.get("postings", [])), "salary": None,
            "salary_disclosure_share": 0.0, "skills": [], "skills_sample_size": 0, "top_employers": [],
            "distinct_employers": 0, "top_titles": [], "recency": {}, "currency": st.COUNTRY_CURRENCY.get(state["plan"]["country"], "USD"),
            "sample_urls": []}


def write_brief(state, *, store: BaseStore):
    stats = state.get("stats") or _no_data_brief(state)
    n = stats["relevant_postings"]
    plan = state.get("plan", {})
    role = plan.get("role") or state["role"]
    loc = plan.get("location") or state["location"]
    notes = list(state.get("assumptions", [])) + list(plan.get("assumptions", []))
    if (role, loc) != (state["role"], state["location"]):
        notes.insert(0, f"Requested '{state['role']}, {state['location']}'; researched '{role}, {loc}' after clarification.")
    if n < MIN_POSTINGS:
        notes.append(f"Only {n} relevant postings after {state.get('retries', 0)} broadening retries (target {MIN_POSTINGS}); all findings are directional.")
    if n > MAX_ANALYSE:
        notes.append(f"Skills were extracted from the newest {MAX_ANALYSE} of {n} relevant postings; volume and pay use all {n}.")
    if stats.get("skills"):
        notes.append("Skill counts come from Adzuna's short description snippets, so they are lower bounds, not full-posting counts.")
    if state.get("api_errors"):
        notes.append(f"{len(state['api_errors'])} jobs-API error(s) occurred; see warnings.")
    user_ccy = (state.get("details") or {}).get("currency")
    if user_ccy and user_ccy.upper() != stats["currency"]:
        notes.append(f"Requested currency {user_ccy} differs from the market's {stats['currency']}; no FX conversion applied.")

    if n == 0:
        draft = BriefDraft(summary=f"No relevant postings were found for {role} in {loc}; no market conclusions can be drawn.",
                           insights=[], recommended_title=role, outlook_rating="Hard to fill",
                           outlook_reason="No postings found: role may be niche or the search too narrow; treat as unassessed.", assumptions=[])
    else:
        draft = llm.call_structured(BriefDraft, [
            SystemMessage(content=(
                "You write a talent-market brief for a customer-success manager. Use ONLY the JSON stats provided; never "
                "invent or recompute numbers. Each insight must cite n_postings taken from the stats (relevant_postings, "
                "salary.n, a skill's postings, an employer's postings, ...). Outlook rubric: 'Favourable' = many postings but "
                "spread over many employers, high pay disclosure, no sign of scarcity; 'Competitive' = many employers "
                "recruiting the same profile or concentrated top employers, pay matters; 'Hard to fill' = few postings, very "
                "specialised skill demands or premium pay signals. Demand-only data rarely proves abundant talent: when many "
                "employers (30+) are hiring at once, prefer 'Competitive' over 'Favourable'. "
                "Be explicit that supply is inferred from demand-side data. "
                "Summary is 2-3 sentences. 3-6 insights. "
                "Do NOT make evaluative claims (e.g. 'competitive pay', 'healthy demand', 'most sought-after') unless "
                "the supporting n is at least 30; for thinner evidence use neutral wording like 'only N postings disclose pay'. "
                "Do not use pay as a reason for the outlook if fewer than 10 postings disclose it. "
                "Never claim there is or is not talent scarcity; say supply is not observed in this data. "
                "recommended_title must be a job title only (no location), specific to the researched role. "
                "'assumptions' must list only interpretation choices you made (e.g. location, role scope), not generic caveats.")),
            HumanMessage(content=f"Researched role: {role}\nLocation: {loc}\nSTATS:\n{json.dumps(stats)}")])

    cap_n = max(n, 0)
    insights = []
    for i in draft.insights:
        k = min(max(i.n_postings, 0), cap_n if i.basis != "salary" else (stats["salary"] or {}).get("n", 0) or cap_n)
        insights.append(Insight(statement=i.statement, n_postings=k,
                                confidence=st.confidence(k, i.basis, stats["salary_disclosure_share"])))
    sal = stats["salary"]
    band = SalaryBand(low=sal["p25"], median=sal["median"], high=sal["p75"], currency=sal["currency"], n_postings=sal["n"]) if sal else None
    brief = MarketBrief(
        role=role, location=loc, summary=draft.summary, insights=insights,
        recommendations=Recommendations(job_title=draft.recommended_title, salary_band=band,
                                        top_skills=[s["skill"] for s in stats["skills"]
                                                    if s["postings"] >= max(2, 0.05 * stats["skills_sample_size"])][:6]),
        hiring_outlook=HiringOutlook(rating=draft.outlook_rating, reason=draft.outlook_reason),
        run_notes=RunNotes(questions_asked=[QA(**c) for c in state.get("clarifications", [])],
                           postings_fetched=stats["total_after_dedupe"], postings_analysed=n,
                           broaden_retries=state.get("retries", 0),
                           assumptions=list(dict.fromkeys(notes)),
                           warnings=state.get("warnings", []) + state.get("api_errors", [])),
        evidence={**stats, "search_plan": plan})
    if user_ccy:
        store.put(("prefs", "default"), "currency", {"value": user_ccy})
    return {"brief": brief.model_dump(), "brief_markdown": to_markdown(brief)}

def route_clarity(state) -> str:
    c = state["clarity"]
    return "clarify" if (not c["is_clear"] and state.get("questions")) else "plan_search"


def clarify(state):
    # NOTE: on resume LangGraph re-runs this node from the top, so nothing before interrupt() may have side effects.
    answers = interrupt({"type": "clarify", "questions": state["questions"]})
    if isinstance(answers, dict):
        answers = list(answers.values())
    if isinstance(answers, str):
        answers = [answers]
    pairs = [{"question": q, "answer": str(a)} for q, a in zip(state["questions"], answers)]
    return {"clarifications": pairs, "clarify_rounds": state.get("clarify_rounds", 0) + 1}
