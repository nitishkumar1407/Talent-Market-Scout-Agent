# Talent Market Scout: write-up (1 page)

**Architecture.** A LangGraph `StateGraph` over a typed `ScoutState` (role/location/details → clarifications → plan →
postings → batch_results → stats → brief). Append-only fields (clarifications, assumptions, batch_results, warnings) use
reducers so parallel `Send` branches merge safely. Nodes: intake, check_clarity, clarify, plan_search, approve_plan,
fetch_postings, dedupe_filter, broaden, analyse_batch (parallel), merge_stats, write_brief. The two required decisions are
conditional edges, not logic hidden in nodes. Key choice: **code computes every number, the LLM only extracts and narrates**,
so each figure traces to postings and the model cannot hallucinate a median.

**Human-in-the-loop.** `check_clarity` (LLM, structured) decides if role/location are specific. If not, `clarify` calls
`interrupt({questions})`; the run is checkpointed (MemorySaver, keyed by `thread_id`) and returns to the caller. The UI/CLI
resumes with `Command(resume=answers)`; the node re-executes, receives the answers, and control returns to `check_clarity`,
which re-checks (vague answers trigger one sharper follow-up; capped at 2 rounds, then proceeds with a logged assumption).
An optional second pause lets the user approve or edit the search plan before any API call.

**Failure modes (honest).** [EDIT after your runs] Skills are undercounted because Adzuna descriptions are truncated.
Salary disclosure is low in some markets, so bands rest on few postings (flagged by confidence tags). The outlook is
inferred from demand only; there is no candidate-supply data. Relevance filtering can drop unusual titles or keep
near-misses. Pay is assumed annual (monthly INR pay would be misread). The clarity judge can over-ask on already-clear requests.

**What's next.** Persistent checkpointer (SQLite/Postgres) and Store; fetch full descriptions for better skill coverage;
evals over a fixed set of role/location pairs; per-source dedupe across publishers; FX conversion; time-to-fill signals
from posting age/reposts; LangSmith tracing.
