# Talent Market Scout: write-up

## Architecture
The agent is a single LangGraph `StateGraph` with a typed state (`ScoutState`, every field listed in the README) and nine
nodes. These are `intake → (clarify) → plan_search → review_plan → fetch_postings → (broaden) → analyse_batch×N → aggregate → write_brief`.
The spec's two decisions are both conditional edges, so routing lives in the graph and not inside a prompt:
`route_after_intake` (clear or ask?) and `route_after_fetch` (enough postings, broaden, or nothing found?).

The main design choice is to **keep the LLM away from the numbers**. The model does what needs judgement: reading the
request, choosing search queries through tool calls, deciding whether a posting is relevant, pulling out the skills
named in it, and writing the summary and outlook. Counting, salary median and middle 50%, recency, employer
concentration and confidence tags are plain Python over the postings. That is why every figure in the brief can be
traced back to real postings, and why the brief only lists sample posting URLs as evidence.
Analysis fans out with `Send`, one branch per 40 postings, and the results merge through `operator.add` reducers. So 200+
postings never hit the context limit, and a failed batch costs only that batch.

## Human-in-the-loop
- **Pause 1, clarify.** `intake` parses the request into a `ParsedRequest` and lists what is ambiguous. If anything is,
  `clarify` calls `interrupt({"questions": [...]})`. The `MemorySaver` checkpointer saves the run under its `thread_id`.
  The CLI or UI then calls `graph.invoke(Command(resume=answers), same_config)`. `clarify` restarts, `interrupt()` now returns the
  answers, they are added to `clarifications`, and the edge goes back to `intake` to parse again with the new
  information. One rule is in code and not in the prompt: a state or region ("Texas") always gets a "whole state or
  one city?" question, because a small model sometimes skipped it. Vague answers are handled with a limit: at most 2
  pauses, then the agent picks the broadest sensible reading and writes it under *assumptions*.
- **Pause 2, optional.** With `review_plan=True` the agent shows its `SearchPlan` before spending API calls, and
  takes either "approve" or a JSON edit (checked through `PlanEdits`).
- **Long-term memory.** A `SqliteStore` keeps user preferences, such as currency, across runs, keyed by `user_id`.

## Failure modes (honest)
- **Skills are undercounted.** Adzuna returns ~500-character description snippets, so "SQL in 10% of data analyst
  postings" means 10% *of snippets*. I cap skill confidence at Medium and say so in the brief, but full descriptions
  would need another data source.
- **Pay is thin in India.** Only 4 of 42 Bangalore postings advertised a salary. The agent reports the median with
  Low confidence and refuses to recommend a band, which is correct but not very useful to a CSM.
- **Hiring outlook is the weakest output.** Job ads show demand, not supply, so the model's
  Favourable/Competitive/Hard-to-fill call rests on proxies (volume, recency, employer spread). It tends to say "Competitive".
- **Model availability.** During testing Gemini 3.8 Flash returned 503 "high demand" for a long stretch. The
  retry → fallback-model chain kept runs going, but a smaller model is less careful (it missed the Texas question until I
  added the code rule).
- **Heuristic pay periods.** INR monthly vs annual is guessed from text hints and value size. A ₹1.2L/month
  salary would be read as annual.
- **Quota.** The Adzuna test plan has 25 calls. I added a disk cache and a page limit, which keeps debugging cheap,
  but a cached answer can be up to `ADZUNA_CACHE_HOURS` old.

## What's next
1. Use a second postings source with full descriptions (or fetch the posting pages where the terms allow it), so skill counts stop being lower bounds.
2. Add a supply signal (e.g. candidate profile counts or how long postings stay open) so the hiring outlook rests on data and not only the model's judgement.
3. Add an evaluation set of 20 requests with expected clarifications, and check that intake asks the right questions.
4. Use `PostgresSaver` + `PostgresStore` and deploy the Streamlit UI, so paused runs survive restarts.
5. Normalise titles (map raw titles to a standard set of job titles) so "SDE II" and "Software Engineer 2" are grouped.
