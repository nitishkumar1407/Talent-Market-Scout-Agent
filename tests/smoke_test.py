"""Offline end-to-end test: fake LLM + fake jobs API. Verifies pause/resume, broaden loop, Send fan-out, stats."""
import sys, uuid, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.update(ADZUNA_APP_ID="x", ADZUNA_APP_KEY="y", BATCH_SIZE="20", MIN_POSTINGS="15")

from langchain_core.messages import AIMessage
from langgraph.types import Command
from scout import llm, tools
from scout.graph import build_graph
from scout.schemas import *

calls = {"fetch": 0, "clarify": 0}


class FakeResp:
    status_code = 200
    def __init__(self, n, offset): self.n, self.offset = n, offset
    def json(self):
        res = [{"id": f"{self.offset}-{i}", "title": "Data Analyst" if i % 7 else "Barista", "company": {"display_name": f"Co{i % 9}"},
                "location": {"display_name": f"Bangalore Area {self.offset}-{i}"}, "salary_min": 800000 + i * 10000 if i % 2 == 0 else None,
                "salary_max": 1000000 + i * 10000 if i % 2 == 0 else None, "salary_is_predicted": "0",
                "created": "2026-12-05T10:00:00Z", "description": "Needs Postgres, SQL, Excel", "redirect_url": f"http://x/{i}"}
               for i in range(self.n)]
        return {"results": res, "count": 999}


def fake_get(url, params):
    calls["fetch"] += 1
    return FakeResp(8 if calls["fetch"] == 1 else 40, calls["fetch"])   # 1st fetch too few -> broaden


tools._http_get = fake_get


class FakeToolModel:
    def invoke(self, msgs):
        if any(m.type == "tool" for m in msgs):
            return AIMessage(content="done")
        return AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "data analyst"}, "id": "t1"}])


def fake_structured(schema, messages, tries=2):
    if schema is ClarifyDecision:
        calls["clarify"] += 1
        role = messages[-1].content
        if "Engineer" in role and "Q:" not in role:
            return ClarifyDecision(is_clear=False, questions=["Which engineering discipline?", "Whole state or a city?"], reason="ambiguous")
        return ClarifyDecision(is_clear=True, questions=[], reason="ok")
    if schema is SearchPlan:
        return SearchPlan(role="Data Analyst", country="in", titles=["Data Analyst"], location="Bangalore", max_days_old=30, target_postings=100, assumptions=["Broadened: x"])
    if schema is BatchAnalysis:
        import json, re
        ids = re.findall(r'"id": "([^"]+)"', messages[-1].content)
        return BatchAnalysis(postings=[PostingSkills(id=i, is_relevant=True, skills=["Postgres", "PostgreSQL", "SQL", "MS Excel"], seniority="mid") for i in ids])
    if schema is BriefDraft:
        return BriefDraft(summary="s", insights=[InsightDraft(statement="SQL dominates", n_postings=500, basis="skills")],
                          recommended_title="Data Analyst", outlook_rating="Competitive", outlook_reason="r", assumptions=[])


llm.call_structured = fake_structured
llm.get_tool_model = lambda t: FakeToolModel()

# 1) clear request, goes straight through, broaden loop used
g = build_graph(); cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
r = g.invoke({"role": "Data Analyst", "location": "Bangalore", "details": {"currency": "INR"}}, cfg)
assert "__interrupt__" not in r, "clear request must not pause"
b = r["brief"]; print("retries:", b["run_notes"]["broaden_retries"], "analysed:", b["run_notes"]["postings_analysed"])
assert b["run_notes"]["broaden_retries"] == 1
skills = {s["skill"]: s["postings"] for s in b["evidence"]["skills"]}
assert skills["postgresql"] == b["run_notes"]["postings_analysed"], "variants merged, counted once per posting"
assert b["insights"][0]["n_postings"] <= b["run_notes"]["postings_analysed"] and b["insights"][0]["confidence"] == "High"
assert b["recommendations"]["salary_band"]["n_postings"] > 0
print(r["brief_markdown"][:600])

# 2) ambiguous request -> pause -> resume on same thread
g2 = build_graph(); cfg2 = {"configurable": {"thread_id": "t2"}}
r2 = g2.invoke({"role": "Engineer", "location": "Texas", "details": {}, "require_plan_approval": True}, cfg2)
p = r2["__interrupt__"][0].value; assert p["type"] == "clarify" and len(p["questions"]) == 2
r2 = g2.invoke(Command(resume=["Data engineer", "Austin"]), cfg2)
assert r2["__interrupt__"][0].value["type"] == "approve_plan"
r2 = g2.invoke(Command(resume={"max_days_old": 60}), cfg2)
assert r2["brief"]["run_notes"]["questions_asked"][0]["answer"] == "Data engineer"
print("OK: pause/resume works; plan edit applied:", r2["brief"]["run_notes"]["assumptions"][:2])
