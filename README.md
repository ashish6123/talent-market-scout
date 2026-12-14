# Talent Market Scout Agent

A human-in-the-loop agent built with **LangGraph** and **LangChain**. It turns a hiring request such as
`"Data Analyst, Bangalore"` into an evidence-backed talent market brief: how many jobs are open, what they pay,
which skills employers ask for, and how hard the role will be to hire. All of it comes from live
[Adzuna](https://developer.adzuna.com/) postings.

```
"Engineer, Texas"
   → agent pauses: "Software, civil, mechanical or electrical?"  "All of Texas or one city?"
   → plans titles + location → calls the jobs API (the model picks the queries) → dedupes
   → too few postings? broaden and fetch again (at most twice)
   → tags postings in parallel batches (relevance, skills, seniority)
   → computes demand / pay / skill numbers in code → writes a structured brief (JSON + Markdown)
```

Sample outputs are in [`samples/`](samples/): one clear request that goes straight through and one ambiguous
request that triggers the clarifying pause.

## The graph

```mermaid
graph TD;
  START([start]) --> intake
  intake -. "unclear" .-> clarify["clarify<br/>⏸ interrupt(): 1-3 questions"]
  clarify --> intake
  intake -. "clear" .-> plan_search
  plan_search --> review_plan["review_plan<br/>⏸ optional: approve/edit plan"]
  review_plan --> fetch_postings["fetch_postings<br/>model calls search_jobs tool"]
  fetch_postings -. "too few, retries left" .-> broaden
  broaden --> fetch_postings
  fetch_postings -. "enough (or retries used): Send per batch" .-> analyse_batch["analyse_batch ×N<br/>(parallel)"]
  fetch_postings -. "nothing found" .-> aggregate
  analyse_batch --> aggregate
  aggregate --> write_brief
  write_brief --> END([end])
```

The two routing decisions the spec asks for are conditional edges in the graph:

| Decision | Function | Rule |
|---|---|---|
| Request clear? | `route_after_intake` | Pause if intake produced questions. A state or region such as "Texas" always gets a "whole state or one city?" question. After 2 pauses the agent goes ahead and writes down what it assumed. |
| Enough postings? | `route_after_fetch` | Go to `broaden` if relevant postings < `plan.min_postings` and fewer than 2 retries are used. Otherwise fan out to `analyse_batch` with `Send`. |

### State (`scout/state.py`)

| Field | Written by | Purpose |
|---|---|---|
| `request`, `review_plan` | input | Raw hiring request; whether to pause for plan approval |
| `parsed` | intake | `ParsedRequest`: role, location, scope, Adzuna country, seniority, work mode, currency |
| `pending_questions` | intake | Questions for the next pause (empty = clear) |
| `clarifications`, `clarify_rounds` | clarify | Q&A gathered across pauses; pause counter (max 2) |
| `assumptions` | intake / review_plan / broaden | Gaps the agent filled itself, shown in the run notes |
| `plan` | plan_search / review_plan / broaden | `SearchPlan`: title variants, keywords, where, country, days, targets |
| `fetch_attempts`, `queries` | fetch_postings | Attempt counter used by the retry rule; every tool call made |
| `postings`, `candidates` | fetch_postings | Deduped postings; those whose title matches the plan keywords |
| `market_total` | fetch_postings | Largest result count Adzuna reported, used as a market-size signal |
| `extractions`, `analysis_errors` | analyse_batch | Per-posting tags from the parallel branches. These two lists have `operator.add` reducers, so parallel results are merged |
| `stats` | aggregate | Every number in the brief, computed in Python |
| `brief`, `brief_markdown` | write_brief | `MarketBrief` JSON and its Markdown rendering |
| `warnings` | any | Problems that didn't stop the run (API errors, thin data, fallbacks) |

## Design decisions

- **The LLM tags postings and writes the summary. Code does the counting.** The model decides relevance, extracts skills and
  reads seniority for each posting (`BatchExtraction`). Counts, salary median and middle 50%, recency, top employers and
  confidence tags are all computed in `scout/stats.py`. So every number in the brief traces back to real postings, and
  the model can't make up a statistic. The narrative step (`BriefNarrative`) only gets numbers that are already computed.
  Its recommended skills are checked against the measured top-skills list.
- **Tool calling:** `search_jobs` is a LangChain `@tool` bound to Gemini. It returns a short text summary to the
  model and puts the full postings in the tool message's `artifact`, so they go into state and not into the
  prompt. The model chooses the queries, how many to make and how many pages. If it makes no call at all, the node
  runs the plan's titles directly and records a warning.
- **Broadening goes in fixed steps**, so retries are predictable. Retry 1: postings up to 60 days old, plus titles without
  seniority words. Retry 2: the whole country, 90 days. Each step is written into the brief's assumptions.
- **Parallel analysis** uses LangGraph's `Send` API: one `analyse_batch` per 40 postings, so any volume (200+)
  fits the context window. Results merge through state reducers. The cost cap is 400 postings, and anything above it is reported.
- **Structured output everywhere** (Pydantic models in `scout/schemas.py`). `call_structured` retries the primary model,
  then the fallback models in order (`GEMINI_FALLBACK_MODEL`, comma-separated). A malformed or failed response counts as
  a failure. If every model fails, each node has a deterministic fallback, so the run still finishes and the brief says so.
- **Salary cleaning:** only salaries the employer advertised are used. Adzuna's own *predicted* salaries are excluded and
  counted. Hourly, daily and monthly figures are annualised, first from text hints ("per hour", "LPA"), then from
  magnitude thresholds for each currency. Values that are not plausible are dropped and counted. A salary band is
  recommended only when at least 5 postings show pay.
- **Confidence tags** depend on how many postings sit behind a finding: High ≥ 50 (≥ 30 for pay), Medium ≥ 15
  (≥ 10 for pay), Low below that. Skill findings are capped at Medium, because Adzuna returns description snippets
  (~500 characters), so skill counts are lower bounds.

### Good-to-have and stretch items

- [x] Minimal web UI that handles both pauses (`app.py`, Streamlit)
- [x] Second pause: approve or edit the search plan before fetching (`--review-plan` / UI checkbox)
- [x] Parallel batch analysis with `Send`
- [x] Retries + fallback models for malformed or failed LLM output
- [x] Long-term memory: a LangGraph `SqliteStore` remembers the user's currency preference across runs (`.store/`)
- [ ] Deployed app (not done in the time box)

## Setup

```bash
git clone https://github.com/ashish6123/talent-market-scout && cd talent-market-scout
python -m venv .venv && .venv/Scripts/activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then fill in the keys below
```

| Variable | Notes |
|---|---|
| `GEMINI_API_KEY` | Free key from <https://aistudio.google.com/apikey> |
| `GEMINI_MODEL` / `GEMINI_FALLBACK_MODEL` | Primary model; comma-separated fallbacks tried in order |
| `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` | Free key from <https://developer.adzuna.com/signup> |
| `ADZUNA_MAX_PAGES` | Pages of 50 per query (each page = 1 API call). Use 1 on the 25-call test plan |
| `ADZUNA_CACHE_HOURS` | Disk cache for API responses so re-runs don't use up quota (0 = off) |

## Run

```bash
# CLI: asks clarifying questions in the terminal
python cli.py "Data Analyst, Bangalore" --save samples/data-analyst-bangalore
python cli.py "Engineer, Texas" --review-plan
# answers can be passed in advance (used for the samples)
python cli.py "Engineer, Texas" --answer "Software engineer" --answer "All of Texas"

# Web UI
streamlit run app.py

# Tests (no API keys needed)
python -m pytest -q
```

## Known limitations

- **Adzuna gives description snippets, not full text**, so skill shares are lower bounds (e.g. SQL shows in only 10% of
  Bangalore data analyst snippets). That is why skill confidence is capped at Medium.
- **Salary disclosure is low in India** (4 of 42 Bangalore postings), so no band is recommended there. In the US most
  postings carry only Adzuna's predicted salary, and those are excluded on purpose.
- **Hiring outlook is a judgement call by the model**, based on volume, recency, employer spread and pay. Job ads
  measure demand, not talent supply, so "Hard to fill" can't be proven from this data alone.
- The relevance filter checks title keywords first, then asks the LLM. A badly chosen keyword can drop relevant titles.
- Adzuna has no remote/hybrid filter, and amounts are not converted between currencies. Both are flagged in the brief's warnings.
- Period detection for pay (hourly vs monthly vs annual) is heuristic. An INR monthly salary above ₹1 lakh would be
  read as annual.
- The `MemorySaver` checkpointer keeps paused runs only in memory, so a paused run is lost if the process restarts.
  For production, use `SqliteSaver`/`PostgresSaver`.

## Project layout

```
scout/
  state.py    typed graph state
  schemas.py  Pydantic models (LLM outputs + final brief)
  nodes.py    nodes + routing functions + prompts
  graph.py    StateGraph wiring, checkpointer, long-term store
  tools.py    Adzuna client (retries, backoff, cache) + search_jobs @tool
  stats.py    deterministic demand / salary / skills maths, confidence thresholds
  render.py   brief → Markdown
cli.py        terminal runner (handles both pauses)
app.py        Streamlit UI (handles both pauses)
samples/      two real runs: brief.json, brief.md, transcript.json (questions asked + answers)
tests/        unit tests for the maths and dedupe
```
