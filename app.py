"""Talent Market Scout: interactive dashboard.  Run:  streamlit run app.py

The UI is a thin layer over the LangGraph agent. It streams node updates live, shows the two
human-in-the-loop pauses (clarifying questions, plan approval) as forms, and resumes the same
thread with Command(resume=...). All numbers shown come from the brief's `evidence`, which is
computed in Python (scout/stats.py), not by the model.
"""
import json
import os
import uuid
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st
from langgraph.types import Command

from scout.graph import build_graph

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")

# ───────────────────────── constants and helpers ─────────────────────────
STAGES = [("intake", "Intake"), ("check_clarity", "Check request"), ("clarify", "Ask you"),
          ("plan_search", "Plan search"), ("approve_plan", "Approve plan"), ("fetch_postings", "Fetch postings"),
          ("dedupe_filter", "Clean & dedupe"), ("broaden", "Broaden"), ("analyse_batch", "Analyse batches"),
          ("merge_stats", "Compute stats"), ("write_brief", "Write brief")]
LABEL = dict(STAGES)
OPTIONAL = {"clarify", "approve_plan", "broaden"}
CONF_COLOR = {"High": "#1f9d55", "Medium": "#d98c00", "Low": "#8a8f98"}
OUTLOOK_COLOR = {"Favourable": "#1f9d55", "Competitive": "#d98c00", "Hard to fill": "#d64545"}
EXAMPLES = {"Clear: Data Analyst, Bangalore": ("Data Analyst", "Bangalore"),
            "Ambiguous: Engineer, Texas": ("Engineer", "Texas")}
GRAPH_DOT = """digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef2f7", fontsize=11];
 clarify [fillcolor="#ffe8b3"]; approve_plan [fillcolor="#ffe8b3"]; analyse_batch [label="analyse_batch\\n(Send × N, parallel)"];
 intake -> check_clarity; check_clarity -> clarify [label="unclear"]; clarify -> check_clarity [label="answers"];
 check_clarity -> plan_search [label="clear"]; plan_search -> approve_plan; approve_plan -> fetch_postings;
 fetch_postings -> dedupe_filter; dedupe_filter -> broaden [label="too few\\n(max 2)"]; broaden -> fetch_postings;
 dedupe_filter -> analyse_batch [label="enough"]; dedupe_filter -> write_brief [label="no data"];
 analyse_batch -> merge_stats -> write_brief; }"""


def money(v, ccy):
    if v is None:
        return "n/a"
    if ccy == "INR":
        return f"₹{v / 1e5:.1f} LPA"
    sym = {"USD": "$", "GBP": "£", "EUR": "€"}.get(ccy)
    return f"{sym}{v:,.0f}" if sym else f"{ccy} {v:,.0f}"


def badge(text, color):
    return (f"<span style='background:{color}26;color:{color};border:1px solid {color}66;"
            f"padding:2px 10px;border-radius:12px;font-size:0.8rem;font-weight:600'>{text}</span>")


def describe(node, u):
    u = u or {}
    if node == "intake":
        return "Request received" + (" (used remembered preference)" if u.get("assumptions") else "")
    if node == "check_clarity":
        return "Request is clear" if u.get("clarity", {}).get("is_clear") or not u.get("questions") \
            else f"Needs clarification ({len(u['questions'])} question(s))"
    if node == "clarify":
        return f"Got {len(u.get('clarifications', []))} answer(s)"
    if node == "plan_search":
        p = u.get("plan", {})
        return f"{', '.join(p.get('titles', [])[:3])} in {p.get('location', '?')} ({p.get('country', '?').upper()})"
    if node == "approve_plan":
        return "Plan confirmed"
    if node == "fetch_postings":
        e = u.get("api_errors", [])
        return f"Fetched {len(u.get('new_postings', []))} postings" + (f" ({len(e)} API error(s), handled)" if e else "")
    if node == "dedupe_filter":
        ps = u.get("postings", [])
        return f"{len(ps)} unique postings, {sum(p['relevant'] for p in ps)} match the role"
    if node == "broaden":
        return f"Too few postings, broadening the search (retry {u.get('retries', '?')})"
    if node == "analyse_batch":
        return f"Analysed a batch of {len(u.get('batch_results', []))} postings"
    if node == "merge_stats":
        return f"{u.get('stats', {}).get('relevant_postings', 0)} relevant postings summarised"
    return "Brief ready" if node == "write_brief" else "done"


def pipeline_html(visited, last):
    chips = []
    for key, label in STAGES:
        if key == last:
            style = "background:#2f6fed;color:white;border:1px solid #2f6fed"
        elif key in visited:
            style = "background:#1f9d5526;color:#1f9d55;border:1px solid #1f9d5566"
        else:
            style = "border:1px dashed #8a8f9899;color:#8a8f98" if key in OPTIONAL else "border:1px solid #8a8f9866;color:#8a8f98"
        chips.append(f"<span style='{style};padding:3px 10px;border-radius:14px;font-size:0.78rem;"
                     f"display:inline-block;margin:2px 3px 2px 0'>{label}</span>")
    return "".join(chips)


# ───────────────────────── session state and graph ─────────────────────────
@st.cache_resource
def graph():
    return build_graph()          # one MemorySaver + Store shared across reruns (needed for pause/resume)


S = st.session_state
for k, v in dict(cfg=None, status="idle", pending=None, trail=[], result=None, history=[], error=None, pause_n=0).items():
    S.setdefault(k, v)


def run_graph(inp):
    """Stream the graph, show live progress, and capture either a pause or the final state."""
    S.pending, S.error = None, None
    with st.status("Agent working…", expanded=True) as box:
        try:
            for ev in graph().stream(inp, S.cfg, stream_mode="updates"):
                for node, upd in ev.items():
                    if node == "__interrupt__":
                        S.pending = upd[0].value
                        S.pause_n += 1
                        continue
                    msg = describe(node, upd)
                    S.trail.append({"time": datetime.now().strftime("%H:%M:%S"), "step": LABEL.get(node, node), "node": node, "detail": msg})
                    box.write(f"**{LABEL.get(node, node)}**: {msg}")
            if S.pending:
                S.status = "paused"
                box.update(label="Waiting for your input", state="complete")
            else:
                S.result = graph().get_state(S.cfg).values
                S.status = "done"
                b = S.result["brief"]
                S.history.append({"label": f"{b['role']} · {b['location']}", "state": S.result, "trail": list(S.trail)})
                box.update(label="Done", state="complete")
        except Exception as e:           # never show a raw traceback to the user
            S.status, S.error = "error", f"{type(e).__name__}: {e}"
            box.update(label="Run failed", state="error")


def set_example(role, loc):
    S.role_in, S.loc_in = role, loc


# ───────────────────────── sidebar ─────────────────────────
with st.sidebar:
    st.header("🔎 New request")
    st.text_input("Role", key="role_in", placeholder="Data Analyst")
    st.text_input("Location", key="loc_in", placeholder="Bangalore")
    with st.expander("Optional details"):
        seniority = st.selectbox("Seniority", ["", "junior", "mid", "senior", "lead"])
        remote = st.selectbox("Work mode", ["", "remote", "on-site", "hybrid"])
        currency = st.text_input("Preferred currency", placeholder="e.g. INR")
        approve = st.checkbox("Let me approve the search plan first", value=False)
    if st.button("Run scout", type="primary", width="stretch", key="run_btn"):
        if not S.role_in.strip() or not S.loc_in.strip():
            st.warning("Enter both a role and a location.")
        else:
            S.cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}      # new thread = new run
            S.trail, S.result, S.pause_n = [], None, 0
            details = {k: v for k, v in dict(seniority=seniority, remote=remote, currency=currency.strip()).items() if v}
            run_graph({"role": S.role_in, "location": S.loc_in, "details": details, "require_plan_approval": approve})
            st.rerun()
    st.caption("Try an example:")
    for name, (r, l) in EXAMPLES.items():
        st.button(name, on_click=set_example, args=(r, l), width="stretch", key=f"ex_{r}")

    view_idx = None
    if S.history:
        st.divider()
        st.subheader("Past runs")
        view_idx = st.selectbox("View", range(len(S.history)), index=len(S.history) - 1,
                                format_func=lambda i: f"{i + 1}. {S.history[i]['label']}")
    with st.expander("Setup check"):
        for key in ["GROQ_API_KEY", "GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"]:
            st.write(("✅ " if os.getenv(key) else "❌ ") + key)
        st.caption(f"Main: `{os.getenv('SCOUT_MODEL', 'not set')}`")
        st.caption(f"Fallback: `{os.getenv('SCOUT_FALLBACK_MODEL', 'not set')}`")
    if S.status != "idle" and st.button("Reset", width="stretch", key="reset_btn"):
        S.status, S.pending, S.result, S.trail, S.error = "idle", None, None, [], None
        st.rerun()

# ───────────────────────── main area ─────────────────────────
st.title("Talent Market Scout Agent")
st.caption("A human-in-the-loop agent that turns a hiring request into an evidence-backed talent market brief.")

if S.status == "idle":
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1. Ask**\n\nGive a role and a location. If it is vague, the agent pauses and asks you.")
    c2.markdown("**2. Gather**\n\nThe model calls a real jobs API, removes duplicates, and broadens the search if too few postings appear.")
    c3.markdown("**3. Brief**\n\nCode computes the numbers, the model writes the narrative, and every insight carries a confidence tag.")
    with st.expander("See the agent graph", expanded=True):
        st.graphviz_chart(GRAPH_DOT, width="stretch")
        st.caption("Yellow nodes are the human-in-the-loop pauses. Pick an example in the sidebar to start.")

elif S.status == "error":
    st.error("The run stopped with an error. Details below; you can reset and try again.")
    st.code(S.error)
    if S.trail:
        st.markdown(pipeline_html({t["node"] for t in S.trail}, S.trail[-1]["node"]), unsafe_allow_html=True)

elif S.status == "paused":
    st.markdown(pipeline_html({t["node"] for t in S.trail}, S.trail[-1]["node"]), unsafe_allow_html=True)
    p = S.pending
    if p["type"] == "clarify":
        with st.chat_message("assistant"):
            st.markdown("I need a bit more information before I search.")
        with st.form(f"clarify_{S.pause_n}"):
            answers = [st.text_input(q, key=f"ans_{S.pause_n}_{i}") for i, q in enumerate(p["questions"])]
            sent = st.form_submit_button("Send answers", type="primary")
        if sent:
            if not all(a.strip() for a in answers):
                st.warning("Please answer every question, or write 'no preference'.")
            else:
                run_graph(Command(resume=answers))
                st.rerun()
    else:
        plan = p["plan"]
        with st.chat_message("assistant"):
            st.markdown(f"Here is my search plan for **{plan.get('role', '')}**. Edit anything, then approve.")
        with st.form(f"plan_{S.pause_n}"):
            titles = st.text_area("Job titles to search (one per line)", "\n".join(plan["titles"]))
            a, b, c = st.columns(3)
            location = a.text_input("Location", plan["location"])
            days = b.slider("Max posting age (days)", 7, 120, min(max(int(plan["max_days_old"]), 7), 120))
            target = c.slider("Target postings", 20, 300, min(max(int(plan["target_postings"]), 20), 300), step=10)
            st.caption(f"Country: {plan['country'].upper()}  ·  " + "  ·  ".join(plan.get("assumptions", [])[:2]))
            ok = st.form_submit_button("Approve and fetch", type="primary")
        if ok:
            edits = {"titles": [t.strip() for t in titles.splitlines() if t.strip()], "location": location.strip(),
                     "max_days_old": days, "target_postings": target}
            same = all(edits[k] == plan[k] for k in edits)
            run_graph(Command(resume="approve" if same else edits))
            st.rerun()

else:  # done
    item = S.history[view_idx if view_idx is not None else -1]
    brief, trail = item["state"]["brief"], item["trail"]
    ev, rn, rec = brief["evidence"], brief["run_notes"], brief["recommendations"]
    ccy = ev.get("currency", "")
    sal = ev.get("salary")

    h1, h2 = st.columns([3, 1])
    h1.subheader(f"{brief['role']} · {brief['location']}")
    h2.markdown(f"<div style='text-align:right;padding-top:8px'>Hiring outlook<br>"
                f"{badge(brief['hiring_outlook']['rating'], OUTLOOK_COLOR[brief['hiring_outlook']['rating']])}</div>",
                unsafe_allow_html=True)
    k = st.columns(5)
    k[0].metric("Relevant postings", ev["relevant_postings"])
    k[1].metric("Distinct employers", ev["distinct_employers"])
    k[2].metric(f"Median pay (n={sal['n']})" if sal else "Median pay", money(sal["median"], ccy) if sal else "n/a", help="Employer-disclosed pay only. With a small n, treat this as directional." if sal else "No disclosed pay")
    k[3].metric("Pay disclosed", f"{ev['salary_disclosure_share']:.0%}")
    age = ev.get("recency", {}).get("median_age_days")
    k[4].metric("Median posting age", f"{age:g} days" if age is not None else "n/a")

    tabs = st.tabs(["Overview", "Skills", "Employers & titles", "Pay", "Run notes", "Agent trail", "Export"])

    with tabs[0]:
        st.info(brief["summary"])
        st.markdown(f"**Why {brief['hiring_outlook']['rating']}:** {brief['hiring_outlook']['reason']}")
        st.markdown("#### Insights")
        for i in brief["insights"] or []:
            st.markdown(f"{badge(i['confidence'], CONF_COLOR[i['confidence']])} &nbsp; {i['statement']} "
                        f"<span style='opacity:.6'>(n={i['n_postings']})</span>", unsafe_allow_html=True)
        if not brief["insights"]:
            st.caption("No insights: not enough data.")
        st.caption("Confidence is set by code: High ≥ 30 supporting postings, Medium 10–29, Low < 10. "
                   "Pay insights are capped at Medium if under 30% of postings disclose pay.")
        st.markdown("#### Recommendations")
        r1, r2, r3 = st.columns(3)
        r1.markdown(f"**Job title**\n\n{rec['job_title']}")
        sb = rec.get("salary_band")
        r2.markdown("**Salary band**\n\n" + (f"{money(sb['low'], ccy)} – {money(sb['high'], ccy)}  \n_median {money(sb['median'], ccy)}, n={sb['n_postings']}_" if sb else "Not enough disclosed pay"))
        r3.markdown("**Lead the job ad with**\n\n" + (", ".join(f"`{s}`" for s in rec["top_skills"]) or "n/a"))

    with tabs[1]:
        sk = ev.get("skills", [])
        if not sk:
            st.info("No skill data for this run.")
        else:
            top = st.slider("Skills to show", 3, len(sk), min(10, len(sk)))
            df = pd.DataFrame(sk[:top])
            chart = alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("share:Q", axis=alt.Axis(format="%", title="Share of analysed postings")),
                y=alt.Y("skill:N", sort="-x", title=None),
                tooltip=["skill", "postings", alt.Tooltip("share:Q", format=".0%")])
            st.altair_chart(chart, width="stretch")
            st.caption(f"Skills were read from {ev['skills_sample_size']} postings. Adzuna gives only short snippets, "
                       "so these are lower bounds. Each skill counts once per posting; spelling variants are merged.")

    with tabs[2]:
        e1, e2 = st.columns(2)
        emp = ev.get("top_employers", [])
        if emp:
            e1.markdown("**Top hiring employers**")
            e1.altair_chart(alt.Chart(pd.DataFrame(emp)).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("postings:Q", title="Postings"), y=alt.Y("employer:N", sort="-x", title=None),
                tooltip=["employer", "postings"]), width="stretch")
            share = emp[0]["postings"] / max(ev["relevant_postings"], 1)
            e1.caption(f"Largest employer holds {share:.0%} of relevant postings. A high share can skew skill counts.")
        tt = ev.get("top_titles", [])
        if tt:
            e2.markdown("**Most common titles**")
            e2.altair_chart(alt.Chart(pd.DataFrame(tt)).mark_bar(cornerRadiusEnd=4, color="#8a63d2").encode(
                x=alt.X("postings:Q", title="Postings"), y=alt.Y("title:N", sort="-x", title=None),
                tooltip=["title", "postings"]), width="stretch")
        if not emp and not tt:
            st.info("No employer or title data for this run.")

    with tabs[3]:
        if not sal:
            st.info("No employer-disclosed pay in this run, so no salary band can be shown.")
        else:
            band = pd.DataFrame([{"low": sal["p25"], "median": sal["median"], "high": sal["p75"], "label": "Middle 50% of disclosed pay"}])
            bar = alt.Chart(band).mark_bar(height=28, cornerRadius=6, color="#2f6fed").encode(
                x=alt.X("low:Q", title=f"Annual pay ({ccy})", scale=alt.Scale(zero=False)), x2="high:Q", y=alt.Y("label:N", title=None))
            tick = alt.Chart(band).mark_tick(color="white", thickness=3, size=32).encode(x="median:Q", y="label:N")
            st.altair_chart(bar + tick, width="stretch")
            m = st.columns(4)
            m[0].metric("25th percentile", money(sal["p25"], ccy))
            m[1].metric("Median", money(sal["median"], ccy))
            m[2].metric("75th percentile", money(sal["p75"], ccy))
            m[3].metric("Postings with pay", sal["n"])
            st.progress(min(ev["salary_disclosure_share"], 1.0), text=f"{ev['salary_disclosure_share']:.0%} of relevant postings disclose pay")
            st.caption("Employer-disclosed pay only: Adzuna's own estimates are excluded. All values are annual, in the market's local currency "
                       f"(no FX conversion). {sal.get('converted_from_hourly', 0)} posting(s) were converted from hourly.")

    with tabs[4]:
        st.markdown(f"**Fetched:** {rn['postings_fetched']} · **Relevant & analysed:** {rn['postings_analysed']} · **Broadening retries:** {rn['broaden_retries']}")
        st.markdown("#### Questions asked")
        if rn["questions_asked"]:
            for qa in rn["questions_asked"]:
                with st.chat_message("assistant"):
                    st.write(qa["question"])
                with st.chat_message("user"):
                    st.write(qa["answer"])
        else:
            st.caption("No clarifying questions were needed.")
        st.markdown("#### Assumptions and notes")
        for a in rn["assumptions"]:
            st.markdown(f"- {a}")
        if rn["warnings"]:
            with st.expander(f"Warnings ({len(rn['warnings'])})"):
                for w in rn["warnings"]:
                    st.warning(w)
        if ev.get("search_plan"):
            with st.expander("Search plan used"):
                st.json(ev["search_plan"])

    with tabs[5]:
        st.markdown(pipeline_html({t["node"] for t in trail}, trail[-1]["node"] if trail else ""), unsafe_allow_html=True)
        st.caption("Green = ran, dashed = optional step that did not run. Each row is one node update streamed from the graph.")
        st.dataframe(pd.DataFrame(trail)[["time", "step", "detail"]], width="stretch", hide_index=True)

    with tabs[6]:
        d1, d2 = st.columns(2)
        d1.download_button("Download brief (JSON)", json.dumps(brief, indent=2), "brief.json", "application/json", width="stretch")
        d2.download_button("Download brief (Markdown)", item["state"]["brief_markdown"], "brief.md", "text/markdown", width="stretch")
        with st.expander("Preview Markdown"):
            st.markdown(item["state"]["brief_markdown"])

    if len(S.history) >= 2:
        with st.expander("Compare all runs this session"):
            rows = []
            for h in S.history:
                b = h["state"]["brief"]; e = b["evidence"]; s = e.get("salary")
                rows.append({"Run": h["label"], "Relevant postings": e["relevant_postings"], "Employers": e["distinct_employers"],
                             "Median pay": money(s["median"], e.get("currency", "")) if s else "n/a",
                             "Pay disclosed": f"{e['salary_disclosure_share']:.0%}", "Outlook": b["hiring_outlook"]["rating"]})
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
