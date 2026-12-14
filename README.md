# Talent Market Scout Agent

A human-in-the-loop AI agent, built with **LangGraph** and **LangChain**, that turns a hiring request such as
*"Data Analyst, Bangalore"* into an evidence-backed talent market brief: how many jobs are open, what they pay,
which skills employers ask for, and how hard the role is likely to be to hire.

I built this as my technical assessment for the AI Enablement Intern role at Joveo.

- Write-up: [`WRITEUP.md`](https://github.com/nitishkumar1407/Talent-Market-Scout-Agent/blob/main/WRITEUP.md)
- Live app: https://talent-market-scout-agent-07.streamlit.app/
  (free hosting sleeps when idle, so the first load can take about a minute)
- Demo walkthrough: TODO: add link before submitting

---

## What it does

1. Takes a role, a location and optional details (seniority, remote or on-site, currency).
2. **Pauses and asks the user 1 to 3 questions** if the request is ambiguous, for example "Engineer" in "Texas".
3. Plans a search, then lets the model call a real jobs API (Adzuna) through a LangChain tool.
4. Removes duplicate postings and keeps only postings that match the role.
5. If there are too few postings, it **broadens the search and tries again, at most twice**.
6. Analyses the postings in parallel batches (skills, pay, demand).
7. Writes a structured brief as JSON and Markdown: summary, insights with confidence tags, recommendations,
   hiring outlook, and run notes.

---

## How the graph works

```
START → intake → check_clarity
                    │ clear                       │ unclear
                    │                             ▼
                    │                     clarify  (PAUSE: interrupt)
                    │                             │ user answers
                    │                             └──→ back to check_clarity
                    ▼
               plan_search → approve_plan  (optional second PAUSE)
                                  │
                                  ▼
          ┌────────────→ fetch_postings  (model decides tool calls)
          │                       │
          │                       ▼
          │                dedupe_filter
          │                       │
      broaden  ◄── too few postings and retries < 2
                                  │ enough, or retries used up
                                  ├── no postings at all ──────────────┐
                                  ▼                                    │
                 Send: one analyse_batch per batch (parallel)          │
                                  │                                    │
                                  ▼                                    ▼
                    merge_stats ──────────────────────────→ write_brief → END
```

| Requirement | Where it is |
|---|---|
| Typed state | `scout/state.py` (reducers on the append-only fields) |
| Pause with `interrupt()`, resume with `Command(resume=...)` | `clarify` and `approve_plan` in `scout/nodes.py` |
| Checkpointer on the same thread | `MemorySaver` in `scout/graph.py` |
| Two routing decisions as conditional edges | `route_clarity` and `route_after_fetch` |
| Jobs API as a `@tool` bound to the model | `search_jobs` in `scout/tools.py` |
| Structured output with Pydantic | `scout/schemas.py`, `call_structured` in `scout/llm.py` |
| Second pause (approve or edit the plan) | `approve_plan` in `scout/nodes.py` |
| Parallel batches with `Send` | `route_after_fetch` and `analyse_batch` |
| Retries and fallback model | `call_structured` in `scout/llm.py` |
| Web UI that handles both pauses | `app.py` (Streamlit dashboard) |
| Long-term memory (bonus) | `InMemoryStore` remembers the currency preference |

---

## Key design decisions

**1. Code does the maths and the model does the reading.**
Counts, medians, percentiles and skill tallies are computed in Python (`scout/stats.py`). The LLM only does two things:
it extracts skills from each posting, and it writes the narrative from numbers that code already computed. So the
model cannot invent a median, and each number can be traced back to postings.

**2. Confidence tags are set by code, not by the model.**

| Tag | Rule |
|---|---|
| High | 30 or more supporting postings |
| Medium | 10 to 29 supporting postings |
| Low | fewer than 10 supporting postings |

A salary insight is capped at Medium if fewer than 30% of postings disclose pay. The reasoning: below about 10
postings a single employer can dominate the result, and from about 30 a median or percentage is reasonably stable.
The model's claimed count is also clamped to the real count.

**3. Salary handling.**
Salaries that Adzuna only *estimated* are excluded, because they are not employer-disclosed. Very small values are
treated as hourly and converted to annual. The brief reports how many postings back the salary band.

**4. Skills are counted once per posting.**
Spelling variants are merged, for example "Postgres" and "PostgreSQL", or "MS Excel" and "Excel", using an alias
table plus the model's canonical naming. A skill is recommended only if at least 2 postings (and 5% of the sample)
mention it.

**5. The agent degrades gracefully instead of crashing.**
A failed batch adds a warning and the run continues. API errors are returned as data, not exceptions. If the model
makes no tool call, or produces a malformed one, a plain search runs for each title. If the main model gives
malformed output, the fallback model is used. If no postings are found, the brief says so instead of inventing numbers.

---

## Setup

Python 3.11 is recommended. It is the version I developed and deployed on.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Check the install works (offline, no keys needed)
python tests/smoke_test.py

# 4. Create your private config file and add your keys
cp .env.example .env               # Windows: copy .env.example .env
```

Get the keys here (all have a free tier):

| Key | Where |
|---|---|
| `GROQ_API_KEY` (main model) | console.groq.com/keys |
| `GOOGLE_API_KEY` (fallback model) | aistudio.google.com/apikey |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | developer.adzuna.com |

`.env` is listed in `.gitignore` and is never committed. `.env.example` contains only empty placeholders.

### Configuration (`.env`)

| Variable | Default in `.env.example` | Meaning |
|---|---|---|
| `SCOUT_MODEL` | `groq:openai/gpt-oss-120b` | Main model |
| `SCOUT_FALLBACK_MODEL` | `google_genai:gemini-3.8-flash` | Used if the main model fails or returns bad output |
| `MIN_POSTINGS` | 15 | Relevant postings needed before the search stops broadening |
| `MAX_RETRIES` | 2 | Maximum number of times the search is broadened |
| `BATCH_SIZE` | 20 | Postings per analysis batch (kept small for free-tier token limits) |
| `MAX_ANALYSE` | 200 | Maximum postings analysed for skills per run (newest first) |

Free-tier model names change often. If you get a "model not found" error, check the current model list in the Groq
console or Google AI Studio and update the names in `.env`. The model must support tool calling.

---

## Run

```bash
# A clear request: goes straight through
python run_cli.py "Data Analyst" "Bangalore" --out samples/clear_data_analyst_bangalore

# An ambiguous request: pauses, asks questions, then asks you to approve the search plan
python run_cli.py "Engineer" "Texas" --approve-plan --out samples/ambiguous_engineer_texas

# Interactive dashboard
streamlit run app.py

# Offline tests (fake model and fake jobs API, no keys needed)
python tests/smoke_test.py        # graph: pause, resume, broaden loop, batches, stats
python tests/ui_smoke_test.py     # dashboard: both pauses and the results page
```

Optional flags for the CLI: `--seniority`, `--remote`, `--currency`, `--approve-plan`, `--out <folder>`.

### The dashboard (`app.py`)

A Streamlit app built on top of the same graph:

- A live agent trail shows each node as it runs.
- Both pauses appear as forms: the clarifying questions, and an editable search plan.
- Results are shown in tabs: Overview (key numbers, insights with colour-coded confidence, recommendations),
  Skills, Employers and titles, Pay (quartile range), Run notes, Agent trail and Export (JSON and Markdown).
- Past runs from the session can be re-opened and compared.

All numbers on screen come from the brief's `evidence`, which code computed.

### How the pause and resume works
1. The graph reaches `clarify` and calls `interrupt({"questions": [...]})`.
2. The run is saved by the checkpointer under a `thread_id` and control returns to the CLI or web page.
3. The user answers, and the app calls `graph.invoke(Command(resume=answers), config)` with the same `thread_id`.
4. The `clarify` node runs again from its first line, receives the answers, adds them to the state, and the graph
   goes back to `check_clarity` to re-check them.
5. If the answers are still vague, it asks once more. After 2 rounds it proceeds with a best guess and records
   that as an assumption.

---

## Deploying (Streamlit Community Cloud)

1. Push the repo to GitHub and sign in at share.streamlit.io with GitHub.
2. Create an app from this repo: branch `main`, main file `app.py`.
3. In Advanced settings choose Python 3.11 and paste the secrets in TOML format (values in quotes):

```toml
GROQ_API_KEY = "..."
GOOGLE_API_KEY = "..."
ADZUNA_APP_ID = "..."
ADZUNA_APP_KEY = "..."
SCOUT_MODEL = "groq:openai/gpt-oss-120b"
SCOUT_FALLBACK_MODEL = "google_genai:gemini-3.8-flash"
```

Secrets are entered in the Community Cloud settings and are never stored in the repo.

---

## Sample runs

| Folder | Request | What it shows |
|---|---|---|
| `samples/clear_data_analyst_bangalore/` | "Data Analyst, Bangalore" | A clear request that goes straight through with no questions |
| `samples/ambiguous_engineer_texas/` | "Engineer, Texas" | The clarifying pause: the agent asked about the discipline and the city |

Each folder has `brief.md`, `brief.json` and `questions.json` (the questions the agent asked, empty for the clear run).

Job data is live, so a rerun on a different day can give different numbers. The sample files are one snapshot.

---

## Project structure

```
scout/
  state.py      typed graph state and reducers
  schemas.py    Pydantic models for every model output and the final brief
  llm.py        model setup, structured output with retries and a fallback model
  tools.py      search_jobs tool (Adzuna) with retries and backoff
  nodes.py      graph nodes and the two routing functions
  stats.py      all counts, medians, percentiles, skill merging, confidence rules
  render.py     turns the brief into Markdown
  graph.py      builds and compiles the StateGraph
run_cli.py      command-line interface
app.py          Streamlit dashboard
.streamlit/     dashboard theme (config.toml)
tests/          smoke_test.py (graph) and ui_smoke_test.py (dashboard)
samples/        two sample runs
```

---

## Known limitations

- **Skill data is thin.** Adzuna returns only a short description snippet, so skill counts are lower bounds. Most
  skills appear in only a few postings, which is why skill insights are often tagged Low.
- **Large employers can skew skills and demand.** One employer with many similar postings, such as one company with
  12 or 14 openings, can pull the skill list toward its own stack.
- **Salary coverage is low and mixes seniority.** In some markets only a small share of postings disclose pay, and
  the median can blend junior and senior roles. The salary band always shows how many postings it rests on.
- **Pay is assumed to be annual.** Very small values are treated as hourly. Monthly pay is not detected.
- **No currency conversion.** Figures are in the market's local currency.
- **The hiring outlook is a judgement, not a measurement.** It is inferred from demand-side data only. There is no
  candidate-supply data. When no postings are found, the brief must still pick one of the three outlooks, so it
  shows "Hard to fill" and states that the role is unassessed.
- **Relevance filtering is imperfect.** A title-matching filter plus a model check decides which postings count.
  In one run 98 postings were fetched and 42 counted as relevant, and unusual title wording can be missed.
- **Skill extraction is capped.** At most `MAX_ANALYSE` of the newest relevant postings are read for skills, while
  volume and pay use all of them.
- **Small skill-naming quirks.** For example `c` and `c++` are counted as separate skills.
- **Free models are not always reliable.** The main model occasionally produces a malformed tool call or invalid
  structured output. The agent catches this and falls back, but a run can still return less data than expected.
- **Results change between runs.** Live job data and small model differences mean counts can shift slightly.
- **Free-tier limits apply.** Large runs can hit token or rate limits. The batch size is kept small, and the
  fallback model helps, but a very large run may still be slow.
- **State is not persistent.** `MemorySaver` and `InMemoryStore` live in memory, so a restart (or the hosted app
  going to sleep) loses paused runs and remembered preferences.

## What I would build next

- A persistent checkpointer and store (SQLite or Postgres) so paused runs survive a restart.
- Fetch full job descriptions for better skill coverage.
- An evaluation set of role and location pairs to measure relevance and skill accuracy.
- Seniority-aware salary bands, and currency conversion.
- Per-employer caps so a single company cannot dominate the skill counts.