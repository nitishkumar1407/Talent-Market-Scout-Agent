"""Headless UI test (Streamlit AppTest) with a fake model and fake jobs API: no keys needed.
Covers: clear run, clarify pause + resume, plan-approval pause + resume, results tabs render."""
import os, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
os.environ.update(ADZUNA_APP_ID="x", ADZUNA_APP_KEY="y", BATCH_SIZE="20", MIN_POSTINGS="15")

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest
from scout import llm, tools
from scout.schemas import *


class Resp:
    status_code = 200
    def json(self):
        return {"count": 99, "results": [
            {"id": f"j{i}", "title": "Data Analyst", "company": {"display_name": f"Co{i % 9}"},
             "location": {"display_name": f"Area {i}"}, "created": "2026-12-05T10:00:00Z",
             "salary_min": 900000 if i % 2 == 0 else None, "salary_max": 1100000 if i % 2 == 0 else None,
             "salary_is_predicted": "0", "description": "SQL, Postgres, Excel", "redirect_url": "http://x"} for i in range(40)]}

tools._http_get = lambda url, params: Resp()

class TM:
    def invoke(self, msgs):
        if any(m.type == "tool" for m in msgs):
            return AIMessage(content="done")
        return AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "data analyst"}, "id": "t1"}])
llm.get_tool_model = lambda t: TM()

def fake(schema, messages, tries=2):
    if schema is ClarifyDecision:
        txt = messages[-1].content
        if "Role: Engineer" in txt and "Q:" not in txt:
            return ClarifyDecision(is_clear=False, questions=["Which discipline?", "Which city?"], reason="vague")
        return ClarifyDecision(is_clear=True, questions=[], reason="ok")
    if schema is SearchPlan:
        return SearchPlan(role="Data Analyst", country="in", titles=["Data Analyst"], location="Bangalore",
                          max_days_old=30, target_postings=100, assumptions=[])
    if schema is BatchAnalysis:
        ids = re.findall(r'"id": "([^"]+)"', messages[-1].content)
        return BatchAnalysis(postings=[PostingSkills(id=i, is_relevant=True, skills=["Postgres", "SQL"], seniority="mid") for i in ids])
    if schema is BriefDraft:
        return BriefDraft(summary="Test summary.", insights=[InsightDraft(statement="Demand is broad", n_postings=40, basis="volume")],
                          recommended_title="Data Analyst", outlook_rating="Competitive", outlook_reason="Many employers.", assumptions=[])
llm.call_structured = fake

def start(at, role, loc, approve=False):
    at.session_state["role_in"], at.session_state["loc_in"] = role, loc
    if approve:
        at.sidebar.checkbox[0].check()
    at.sidebar.button(key="run_btn").click().run()
    assert not at.exception, at.exception

# 1) clear request: straight to results
at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
assert not at.exception
start(at, "Data Analyst", "Bangalore")
assert at.session_state["status"] == "done", at.session_state["status"]
assert len(at.tabs) == 7 and len(at.metric) >= 5
print("1 clear run OK, metrics:", [m.value for m in at.metric][:5])

# 2) ambiguous request: pause -> answer -> plan approval pause -> approve -> results
at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
start(at, "Engineer", "Texas", approve=True)
assert at.session_state["status"] == "paused" and at.session_state["pending"]["type"] == "clarify"
for t in at.text_input:
    if t.key and t.key.startswith("ans_"):
        t.set_value("software")
at.button[[b.label for b in at.button].index("Send answers")].click().run()
assert not at.exception, at.exception
assert at.session_state["pending"]["type"] == "approve_plan", at.session_state["pending"]
at.button[[b.label for b in at.button].index("Approve and fetch")].click().run()
assert not at.exception, at.exception
assert at.session_state["status"] == "done"
qa = at.session_state["result"]["brief"]["run_notes"]["questions_asked"]
assert len(qa) == 2 and qa[0]["answer"] == "software"
assert len(at.session_state["history"]) == 1
print("2 clarify + plan approval OK; answers recorded:", [q["answer"] for q in qa])
