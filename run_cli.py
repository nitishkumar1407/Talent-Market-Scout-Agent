"""CLI: python run_cli.py "Engineer" "Texas" [--approve-plan] [--out samples/run1]"""
import argparse, json, uuid
from pathlib import Path
from langgraph.types import Command
from scout.graph import build_graph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role"); ap.add_argument("location")
    ap.add_argument("--seniority"); ap.add_argument("--remote"); ap.add_argument("--currency")
    ap.add_argument("--approve-plan", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args()

    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}      # same thread_id = resume the same run
    details = {k: v for k, v in dict(seniority=a.seniority, remote=a.remote, currency=a.currency).items() if v}
    res = graph.invoke({"role": a.role, "location": a.location, "details": details,
                        "require_plan_approval": a.approve_plan}, cfg)
    while "__interrupt__" in res:                                  # graph paused: ask, then resume
        payload = res["__interrupt__"][0].value
        if payload["type"] == "clarify":
            print("\nI need a bit more information:")
            answers = [input(f"  {i}. {q}\n     > ") for i, q in enumerate(payload["questions"], 1)]
            res = graph.invoke(Command(resume=answers), cfg)
        else:
            print("\nProposed search plan:\n", json.dumps(payload["plan"], indent=2))
            edit = input("Press Enter to approve, or paste JSON edits: ").strip()
            res = graph.invoke(Command(resume=json.loads(edit) if edit else "approve"), cfg)

    print("\n" + res["brief_markdown"])
    if a.out:
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        (out / "brief.md").write_text(res["brief_markdown"])
        (out / "brief.json").write_text(json.dumps(res["brief"], indent=2))
        (out / "questions.json").write_text(json.dumps(res["brief"]["run_notes"]["questions_asked"], indent=2))


if __name__ == "__main__":
    main()
