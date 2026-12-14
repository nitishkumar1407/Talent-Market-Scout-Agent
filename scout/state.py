"""Typed graph state. Fields with a reducer (Annotated[..., add]) are APPENDED by nodes
(and by parallel Send branches); all other fields are overwritten by the last writer."""
from operator import add
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    # --- Step 1: intake ---
    role: str
    location: str
    details: dict                       # optional: seniority, remote, currency
    require_plan_approval: bool         # enables the 2nd human pause

    # --- Step 2: clarification (human-in-the-loop) ---
    clarity: dict                       # last ClarifyDecision
    questions: list[str]                # questions currently shown to the user
    clarifications: Annotated[list[dict], add]   # accumulated {question, answer}
    clarify_rounds: int                 # cap to avoid endless loops on vague answers

    # --- Step 3: plan + gather ---
    plan: dict                          # SearchPlan
    retries: int                        # broaden attempts used (max MAX_RETRIES)
    assumptions: Annotated[list[str], add]
    new_postings: list[dict]            # output of latest fetch (pre-dedupe)
    postings: list[dict]                # deduped, flagged pool across retries
    api_errors: Annotated[list[str], add]

    # --- Step 4: analysis (fan-out via Send, merged by reducer) ---
    batch_results: Annotated[list[dict], add]
    warnings: Annotated[list[str], add]
    stats: dict                         # deterministic numbers (single source of truth)

    # --- Step 5: output ---
    brief: dict
    brief_markdown: str
