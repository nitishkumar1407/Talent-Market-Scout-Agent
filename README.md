# Talent Market Scout Agent

A human-in-the-loop agent (LangGraph + LangChain) that turns a hiring request ("Data Analyst, Bangalore") into an
evidence-backed market brief: open postings, pay, in-demand skills, and a hiring outlook, as JSON and Markdown.

## Graph
```
START → intake → check_clarity ──clear──────────────┐
             ▲        │ unclear                      ▼
             └─ clarify (interrupt) ◄┘         plan_search → approve_plan (optional interrupt)
                                                         ↓
              ┌────────── broaden ◄─ too few (<MIN, ≤2 retries) ─ dedupe_filter ◄─ fetch_postings (LLM + search_jobs tool)
              └──────────────► fetch_postings                │ enough / retries used up
                                                             ▼
                              Send × N batches → analyse_batch → merge_stats → write_brief → END
```
- **State**: `scout/state.py` (typed, reducers on append-only fields).
- **Pauses**: `interrupt()` in `clarify` and `approve_plan`; resumed with `Command(resume=...)` on the same `thread_id` (MemorySaver).
- **Routing in the graph**: `route_clarity` and `route_after_fetch` are conditional edges.
- **Tool calling**: `search_jobs` (`@tool`, Adzuna) is bound to the model, which chooses the calls; a deterministic fallback runs if it makes none.
- **Structured output**: every LLM result is a Pydantic model (`scout/schemas.py`); retry + optional fallback model.
- **Evidence**: all counts, medians, percentiles and skill tallies are computed in Python (`scout/stats.py`); the LLM only extracts skills per posting and writes narrative from those stats.
- **Memory (bonus)**: `InMemoryStore` remembers your currency preference across runs in the same process.

### Confidence thresholds
High ≥ 30 supporting postings · Medium 10–29 · Low < 10. Salary insights are capped at Medium if < 30% of postings disclose pay.
Set in code from `n_postings` (the LLM cannot override them). Rationale: below ~10 a single employer can dominate; at 30+ a median/percentage is reasonably stable.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # add LLM key + Adzuna app id/key (free at developer.adzuna.com)
```
## Run
```bash
python run_cli.py "Data Analyst" "Bangalore" --out samples/clear_data_analyst_bangalore
python run_cli.py "Engineer" "Texas" --approve-plan --out samples/ambiguous_engineer_texas
streamlit run app.py
python tests/smoke_test.py        # offline test, no keys needed
```

## Known limitations
- Adzuna `description` is a truncated snippet, so skills are under-counted; salary coverage is low in some markets (India).
- Adzuna-predicted salaries are excluded; pay is assumed annual unless tiny (treated as hourly ×2080). Monthly pay is not detected.
- No FX conversion: figures are in the market's local currency.
- "Hiring outlook" is inferred from demand-side data only (no supply/candidate data), so it is a judgement, not a measurement.
- Title relevance uses a token-overlap pre-filter plus an LLM check; unusual title phrasing can be missed.
- MemorySaver/InMemoryStore are in-process: a restart loses paused runs and preferences.
