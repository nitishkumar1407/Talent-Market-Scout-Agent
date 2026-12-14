# Talent Market Scout Agent: Write-up

## 1. Architecture

I built the agent as an explicit LangGraph `StateGraph` over a typed `ScoutState`. The state moves through the run in
stages: request (role, location, details) → clarifications → search plan → postings → batch results → stats → brief.
Fields that only grow (clarifications, assumptions, batch results, warnings) use reducers, so parallel branches can
write to them without overwriting each other.

The nodes are: intake, check_clarity, clarify, plan_search, approve_plan, fetch_postings, dedupe_filter, broaden,
analyse_batch, merge_stats and write_brief. The two required decisions are conditional edges in the graph, not
`if` statements hidden inside nodes: `route_clarity` (ask or skip) and `route_after_fetch` (enough postings, or
broaden at most twice). After fetching, `Send` runs one `analyse_batch` per batch in parallel.

My main design choice is that **code computes every number and the LLM only reads and writes.** The model extracts
skills from each posting and writes the narrative, but counts, medians, percentiles and confidence tags are computed
in Python (High ≥30 supporting postings, Medium 10–29, Low <10). This way the model cannot invent a figure, and every
number in the brief traces back to specific postings.

## 2. Human-in-the-loop

The agent pauses at `clarify`. First `check_clarity` (structured LLM output) decides whether the role and location are
specific enough. If not, `clarify` calls `interrupt()` with 1–3 questions, the checkpointer (`MemorySaver`) saves the
run under a `thread_id`, and control returns to the CLI or web page. When the user answers, the app calls
`Command(resume=answers)` on the same `thread_id`. The node re-runs from its first line, receives the answers, stores
them in the state, and control goes back to `check_clarity` to re-check them. A vague answer triggers one sharper
follow-up, and after 2 rounds the agent proceeds with a best guess and logs it as an assumption. An optional second
pause lets the user approve or edit the search plan before any API call is made.

## 3. Failure modes

- **Skill counts are lower bounds.** Adzuna returns only a short description snippet, so most skills appear in just a
  few postings (SQL was in 10% of the Bangalore postings). Skill insights are therefore often tagged Low.
- **One employer can skew the picture.** In the Austin run, one company had 12 of 77 postings, which pulled the skill
  list toward its own stack.
- **Salary is thin and mixed.** Only 4 of 40 Bangalore postings and 9 of 77 Austin postings disclose pay, and the
  median blends junior and senior roles because the plan searches several title variants.
- **The hiring outlook is a judgement.** It comes from demand-side data only, with no candidate-supply data.
- **Relevance filtering is imperfect.** In one run, 98 postings were fetched and 42 counted as relevant. Unusual job
  titles can be missed, and near-misses can slip in.
- **Results vary between runs.** Live data and model variation moved one count from 42 to 40.
- **Model reliability.** On the free tier, Groq sometimes failed on structured output and the Gemini fallback took
  over. I also found a real bug while testing: the clarifier asked one question per round, which used up the 2-round
  cap and produced a false "still ambiguous" note. I fixed it by asking all questions in one round.
- **Smaller limits.** Pay is assumed annual (monthly pay would be misread), and there is no currency conversion.

## 4. What's next

- A persistent checkpointer and store (SQLite or Postgres) so paused runs survive a restart.
- Fetch full job descriptions to improve skill coverage.
- An evaluation set of role and location pairs to measure relevance and skill accuracy.
- Per-employer caps and seniority-aware salary bands.
- Currency conversion and tracing with LangSmith.