"""Graph nodes and routing functions."""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from datetime import datetime, timezone

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.config import get_config, get_store
from langgraph.types import Send, interrupt

from . import stats as S
from .config import StructuredOutputError, call_structured, get_llm
from .render import render_markdown
from .schemas import (
    ADZUNA_COUNTRIES, BatchExtraction, BriefNarrative, HiringOutlook, Insight, MarketBrief,
    ParsedRequest, PlanEdits, QA, Recommendations, RunNotes, SalaryBand, SearchPlan,
)
from .state import ScoutState, merged
from .tools import search_jobs

log = logging.getLogger("scout")

MAX_CLARIFY_ROUNDS = 2      # pause at most twice; then proceed on stated assumptions
MAX_RETRIES = 2             # broaden-and-refetch at most twice (spec)
MAX_TOOL_CALLS = 4          # search_jobs calls per fetch attempt
BATCH_SIZE = 40             # postings per LLM analysis call
MAX_ANALYSE = 400           # cost cap; extra postings are counted but not analysed
SENIORITY_WORDS = r"\b(senior|sr\.?|junior|jr\.?|lead|principal|staff|head|intern|trainee|associate|entry[- ]level)\b"


# ---------------------------------------------------------------- long-term memory
def _prefs_namespace() -> tuple[str, str]:
    user = (get_config().get("configurable") or {}).get("user_id", "default")
    return ("prefs", str(user))


def _load_prefs() -> dict:
    try:
        store = get_store()
    except Exception:  # graph compiled without a store
        return {}
    if store is None:
        return {}
    item = store.get(_prefs_namespace(), "defaults")
    return dict(item.value) if item else {}


def _save_prefs(**values) -> None:
    try:
        store = get_store()
    except Exception:
        return
    if store is None:
        return
    prefs = _load_prefs()
    prefs.update({k: v for k, v in values.items() if v})
    store.put(_prefs_namespace(), "defaults", prefs)


# ---------------------------------------------------------------- Step 1: intake
INTAKE_SYSTEM = """You turn a recruiter's hiring request into search parameters for the Adzuna job board.
Adzuna covers these country codes only: {codes}.

Decide is_clear:
- The role is ambiguous when the title spans different professions, e.g. "Engineer" (software, civil, mechanical, electrical?) or "Manager" with no domain. "Data Analyst" or "Java Developer" are clear.
- The location is ambiguous when it is a large region that could mean the whole region or one city (e.g. "Texas", "Maharashtra"), when the name exists in several countries, or when it is missing.
- If the location's country is not in the list above, ask which covered market to use.
- Seniority, work mode and currency are optional: never ask about them alone.

When not clear, write 1-3 short questions. Each question must change the search, and should offer options, e.g. "Software, civil or mechanical engineer?".
Use the answers already given. If an answer is vague ("any", "not sure", "whatever"), choose the broadest sensible reading and write it in assumptions instead of asking again.
{round_rule}
Never invent a seniority, work mode or currency the user did not give. Use lowercase two-letter country codes."""


def intake(state: ScoutState) -> dict:
    rounds = state.get("clarify_rounds", 0)
    prefs = _load_prefs()
    round_rule = ("You have already asked the maximum number of times: set is_clear=true, ask nothing, "
                  "and record assumptions for anything still vague." if rounds >= MAX_CLARIFY_ROUNDS else "")
    qa = "\n".join(f"Q: {c['question']}\nA: {c['answer']}" for c in state.get("clarifications") or []) or "(none yet)"
    human = (f"Hiring request: {state['request']}\n\nClarifications so far:\n{qa}\n\n"
             f"Saved user preferences from earlier runs: {json.dumps(prefs) if prefs else '(none)'}")
    warnings = []
    try:
        parsed = call_structured(ParsedRequest, [
            SystemMessage(INTAKE_SYSTEM.format(codes=", ".join(ADZUNA_COUNTRIES), round_rule=round_rule)),
            HumanMessage(human),
        ])
    except StructuredOutputError as e:
        warnings.append(f"intake model failed ({e}); asked the user directly")
        parsed = ParsedRequest(is_clear=False, questions=["Which job role exactly, and in which city or region?"])

    # Guard rails the model must not talk its way around
    if parsed.country_code:
        parsed.country_code = parsed.country_code.lower()
    if parsed.is_clear and (not parsed.role or parsed.country_code not in ADZUNA_COUNTRIES):
        parsed.is_clear = False
        if not parsed.questions:
            parsed.questions = ["Which role and which city/region (in a country Adzuna covers) should I search?"]
    # A state/region could mean the whole region or one city: ask once, unless already answered
    asked_location = any(re.search(r"city|region|state|whole|where|location", c["question"], re.I)
                         for c in state.get("clarifications") or [])
    if (parsed.location_scope == "region" and rounds < MAX_CLARIFY_ROUNDS and not asked_location
            and not any(re.search(r"city|whole|where|location", q, re.I) for q in parsed.questions)):
        parsed.is_clear = False
        parsed.questions.append(f"Should I search all of {parsed.location}, or one city in it (which)?")
    if not parsed.is_clear and not parsed.questions:
        parsed.questions = ["Could you name the exact role and the city or region to search?"]
    parsed.questions = parsed.questions[:3]

    assumptions = list(parsed.assumptions)
    if rounds >= MAX_CLARIFY_ROUNDS and not parsed.is_clear:
        # Still vague after two pauses: proceed rather than loop forever
        parsed.is_clear, parsed.questions = True, []
        if not parsed.role:
            parsed.role = state["request"].split(",")[0].strip() or "unspecified role"
            assumptions.append(f"Role still unclear after {rounds} rounds; searched for '{parsed.role}'")
        if parsed.country_code not in ADZUNA_COUNTRIES:
            parsed.country_code = "us"
            assumptions.append("Country unclear or not covered by Adzuna; defaulted to the US market")
    if not parsed.currency and prefs.get("currency"):
        assumptions.append(f"Currency preference '{prefs['currency']}' remembered from an earlier run")
        parsed.currency = prefs["currency"]
    _save_prefs(currency=parsed.currency)

    return {
        "parsed": parsed.model_dump(),
        "pending_questions": [] if parsed.is_clear else parsed.questions,
        "assumptions": assumptions,
        "warnings": merged(state, "warnings", *warnings),
    }


def route_after_intake(state: ScoutState) -> str:
    return "clarify" if state.get("pending_questions") else "plan_search"


# ---------------------------------------------------------------- Step 2: human-in-the-loop
def clarify(state: ScoutState) -> dict:
    questions = state["pending_questions"]
    answer = interrupt({"kind": "clarify", "questions": questions})
    # Accept a list (one answer per question), a dict {question: answer} or one string for all
    if isinstance(answer, dict):
        pairs = [(q, str(answer.get(q, ""))) for q in questions]
    elif isinstance(answer, list):
        pairs = [(q, str(a)) for q, a in zip(questions, answer)]
    else:
        pairs = [(" / ".join(questions), str(answer))]
    qa = [{"question": q, "answer": a.strip() or "(no answer)"} for q, a in pairs]
    return {
        "clarifications": merged(state, "clarifications", *qa),
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
        "pending_questions": [],
    }


# ---------------------------------------------------------------- Step 3: plan
PLAN_SYSTEM = """You plan a job-board search for a talent market analysis.
Give 2-4 title_variants that real employers use on job boards for this role, most specific first (include seniority only if the user gave one).
must_match_keywords: 1-3 lowercase words; a posting title must contain one to count as relevant (e.g. ["analyst"] for Data Analyst, ["civil"] for civil engineer).
where: the city or region as Adzuna would understand it; empty string for a whole-country or remote search.
Keep max_days_old 30, target_postings 120, min_postings 25 unless the role is clearly niche (then min_postings 15)."""


def plan_search(state: ScoutState) -> dict:
    p = state["parsed"]
    try:
        plan = call_structured(SearchPlan, [SystemMessage(PLAN_SYSTEM), HumanMessage(json.dumps(p))])
    except StructuredOutputError as e:
        role = p.get("role") or "job"
        plan = SearchPlan(title_variants=[role], must_match_keywords=[role.split()[-1].lower()],
                          where=p.get("location") or "", country_code=p.get("country_code") or "us")
        return {"plan": plan.model_dump(), "warnings": merged(state, "warnings", f"plan model failed ({e}); used the role as the only query")}
    plan.country_code = p.get("country_code") or plan.country_code
    plan.must_match_keywords = [k.lower().strip() for k in plan.must_match_keywords if k.strip()]
    plan.title_variants = list(dict.fromkeys(t.strip() for t in plan.title_variants if t.strip()))[:4]
    plan.max_days_old = min(max(plan.max_days_old, 7), 90)
    if p.get("location_scope") in ("country", "remote"):
        plan.where = ""
    return {"plan": plan.model_dump()}


def review_plan(state: ScoutState) -> dict:
    """Optional second pause: the user approves or edits the plan before any API call."""
    if not state.get("review_plan"):
        return {}
    resp = interrupt({"kind": "approve_plan", "plan": state["plan"]})
    if isinstance(resp, str) and resp.strip().startswith("{"):
        try:
            resp = json.loads(resp)
        except json.JSONDecodeError:
            return {"warnings": merged(state, "warnings", "Plan edit was not valid JSON; kept the original plan")}
    if not isinstance(resp, dict):
        return {}  # "ok", "", "approve" ... -> keep plan
    edits = PlanEdits.model_validate(resp).model_dump(exclude_none=True)
    if not edits:
        return {}
    return {"plan": {**state["plan"], **edits},
            "assumptions": merged(state, "assumptions", f"User edited the search plan: {json.dumps(edits)}")}


FETCH_SYSTEM = """You gather real job postings for a market analysis with the search_jobs tool.
Call search_jobs once per title variant in the plan, all in parallel, using the plan's where, country and max_days_old.
Choose pages (1-4, 50 postings each) so the calls together can reach the target; use more pages for high-volume roles.
Do not repeat a query listed as already run. After seeing results, make further calls only if the total is far below
the target and you have a genuinely different query; otherwise answer "done"."""


def _dedupe(postings: list[dict]) -> list[dict]:
    seen_ids, seen_keys, out = set(), set(), []
    for p in postings:
        key = (re.sub(r"\W+", " ", p["title"].lower()).strip(), p["company"].lower(), p["location"].lower())
        if p["id"] in seen_ids or key in seen_keys:
            continue
        seen_ids.add(p["id"])
        seen_keys.add(key)
        out.append(p)
    return out


def _is_candidate(p: dict, keywords: list[str]) -> bool:
    title = p["title"].lower()
    return not keywords or any(re.search(rf"\b{re.escape(k)}", title) for k in keywords)


def fetch_postings(state: ScoutState) -> dict:
    plan = state["plan"]
    attempt = state.get("fetch_attempts", 0) + 1
    already = state.get("queries") or []
    llm = get_llm().bind_tools([search_jobs])
    msgs = [SystemMessage(FETCH_SYSTEM), HumanMessage(
        f"Search plan: {json.dumps(plan)}\nFetch attempt {attempt} of {MAX_RETRIES + 1}.\n"
        f"Queries already run: {json.dumps(already) if already else 'none'}\n"
        f"Relevant postings so far: {len(state.get('candidates') or [])}")]
    warnings, queries, fetched, totals, calls = [], [], [], [], 0

    def run(tool_calls) -> list[ToolMessage]:
        nonlocal calls
        out = []
        for tc in tool_calls:
            if calls >= MAX_TOOL_CALLS:
                out.append(ToolMessage("skipped: tool-call limit reached", tool_call_id=tc["id"]))
                continue
            calls += 1
            tm = search_jobs.invoke({**tc, "type": "tool_call"})
            art = tm.artifact or {}
            queries.append(art.get("query", str(tc["args"])))
            if art.get("error"):
                warnings.append(f"Jobs API error on '{art.get('query')}': {art['error']}")
            fetched.extend(art.get("postings") or [])
            totals.append(art.get("total_count") or 0)
            out.append(tm)
        return out

    for _ in range(2):  # model picks the calls, sees results, may add a follow-up round
        try:
            ai = llm.invoke(msgs)
        except Exception as e:  # noqa: BLE001
            warnings.append(f"model error while planning tool calls: {e}")
            break
        if not ai.tool_calls:
            break
        msgs += [ai, *run(ai.tool_calls)]
        if calls >= MAX_TOOL_CALLS:
            break

    if calls == 0:  # model never called the tool: run the plan directly so the run still has data
        warnings.append("Model made no tool calls; ran the plan's title variants directly")
        run([{"name": "search_jobs", "id": f"direct-{i}", "args": {
            "what": t, "where": plan["where"], "country": plan["country_code"],
            "max_days_old": plan["max_days_old"], "pages": 2}} for i, t in enumerate(plan["title_variants"])])

    postings = _dedupe((state.get("postings") or []) + fetched)
    candidates = [p for p in postings if _is_candidate(p, plan.get("must_match_keywords") or [])]
    return {
        "fetch_attempts": attempt,
        "queries": already + queries,
        "postings": postings,
        "candidates": candidates,
        "market_total": max([state.get("market_total", 0), *totals]),
        "warnings": merged(state, "warnings", *warnings),
    }


def route_after_fetch(state: ScoutState):
    """Enough postings? -> analyse in parallel batches. Too few? -> broaden (max twice)."""
    cands = state.get("candidates") or []
    if len(cands) < state["plan"]["min_postings"] and state["fetch_attempts"] <= MAX_RETRIES:
        return "broaden"
    if not cands:
        return "aggregate"
    work = cands[:MAX_ANALYSE]
    return [Send("analyse_batch", {"batch": work[i:i + BATCH_SIZE], "parsed": state["parsed"], "batch_index": i // BATCH_SIZE})
            for i in range(0, len(work), BATCH_SIZE)]


def broaden(state: ScoutState) -> dict:
    """Deterministic ladder so retries are predictable and explainable.
    Retry 1: older postings + titles without seniority words. Retry 2: whole country, 90 days."""
    plan = dict(state["plan"])
    n = len(state.get("candidates") or [])
    if state["fetch_attempts"] == 1:
        bare = [re.sub(SENIORITY_WORDS, "", t, flags=re.I).strip() for t in plan["title_variants"]]
        role = (state["parsed"].get("role") or "").strip()
        plan["title_variants"] = list(dict.fromkeys([*plan["title_variants"], *bare, role]))[:5]
        plan["title_variants"] = [t for t in plan["title_variants"] if t]
        plan["max_days_old"] = max(plan["max_days_old"], 60)
        note = f"Only {n} relevant postings at first; widened to {plan['max_days_old']} days and added broader titles"
    else:
        old_where = plan["where"] or "the whole country"
        plan["where"], plan["max_days_old"] = "", 90
        note = f"Still only {n} relevant postings; widened location from '{old_where}' to the whole country, 90 days"
    return {"plan": plan, "assumptions": merged(state, "assumptions", note)}


# ---------------------------------------------------------------- Step 4: analyse
ANALYSE_SYSTEM = """You tag job postings for a talent market analysis of: {role} (seniority: {seniority}).
For every posting id given, return one entry:
- relevant: true only if the job is really this role family (a "Data Analyst" search returning "Data Entry Operator" is not relevant). Location does not matter.
- skills: concrete skills, tools, languages, platforms or certifications explicitly named in the text. No soft skills like communication or teamwork. Use canonical names (PostgreSQL, Power BI, Excel, JavaScript). Texts are short snippets: never guess skills that are not written.
- seniority: from the title/text; "unknown" if not stated."""


def analyse_batch(payload: dict) -> dict:
    batch, parsed = payload["batch"], payload["parsed"]
    items = [{"id": p["id"], "title": p["title"], "company": p["company"], "text": p["description"][:700]} for p in batch]
    msgs = [SystemMessage(ANALYSE_SYSTEM.format(role=parsed.get("role"), seniority=parsed.get("seniority") or "any")),
            HumanMessage(json.dumps(items, ensure_ascii=False))]

    def blank(p):
        return {"id": p["id"], "relevant": True, "skills": [], "seniority": "unknown", "tagged": False}

    try:
        res = call_structured(BatchExtraction, msgs)
    except StructuredOutputError as e:
        return {"extractions": [blank(p) for p in batch],
                "analysis_errors": [f"batch {payload['batch_index']} ({len(batch)} postings) not tagged: {e}"]}
    facts = {f.id: f for f in res.postings}
    out = [{**facts[p["id"]].model_dump(), "tagged": True} if p["id"] in facts else blank(p) for p in batch]
    missing = sum(not o["tagged"] for o in out)
    errs = [f"batch {payload['batch_index']}: model skipped {missing} postings"] if missing else []
    return {"extractions": out, "analysis_errors": errs}


def aggregate(state: ScoutState) -> dict:
    cands = state.get("candidates") or []
    ex = {e["id"]: e for e in state.get("extractions") or []}
    analysed = [p for p in cands if p["id"] in ex]
    relevant = [p for p in analysed if ex[p["id"]].get("relevant", True)]
    tagged = [p for p in relevant if ex[p["id"]].get("tagged")]
    currency = ADZUNA_COUNTRIES.get(state["plan"]["country_code"], "USD")
    warnings = list(state.get("analysis_errors") or [])
    if len(cands) > MAX_ANALYSE:
        warnings.append(f"{len(cands)} relevant-looking postings; analysed the first {MAX_ANALYSE} to cap cost")
    return {
        "stats": {
            "currency": currency,
            "n_candidates": len(cands),
            "n_analysed": len(analysed),
            "n_dropped_irrelevant": len(analysed) - len(relevant),
            "demand": S.demand_stats(relevant),
            "salary": S.salary_stats(relevant, currency),
            "skills": [{"skill": k, "postings": v} for k, v in S.count_skills([ex[p["id"]]["skills"] for p in tagged]).most_common(15)],
            "skills_basis": len(tagged),
            "seniority_mix": dict(Counter(ex[p["id"]]["seniority"] for p in tagged)),
            "evidence": [p["url"] for p in relevant[:8] if p.get("url")],
        },
        "warnings": merged(state, "warnings", *warnings),
    }


# ---------------------------------------------------------------- Step 5: brief
NARRATIVE_SYSTEM = """You write the narrative parts of a talent market brief for a customer success manager.
All numbers are already computed: use only numbers that appear in the input, never new ones.
Outlook rules: Favourable = postings are few relative to a normal market and pay is standard; Competitive = many employers
hiring the same profile, pay and ad quality matter; Hard to fill = scarce, specialised skills or premium pay signals.
Base the outlook on volume, recency, employer spread and pay, and name the signal in the reason."""


def _insights(st: dict, plan: dict, market_total: int) -> list[Insight]:
    d, sal, cur = st["demand"], st["salary"], st["currency"]
    n, out = d["n_relevant"], []
    place = plan["where"] or plan["country_code"].upper()
    if n == 0:
        return [Insight(dimension="demand", finding=f"No relevant postings found for this role in {place}.", confidence="Low", postings_count=0)]
    out.append(Insight(dimension="demand", confidence=S.confidence(n, 50, 15), postings_count=n, finding=(
        f"{n} relevant postings in {place} in the last {plan['max_days_old']} days"
        + (f"; Adzuna reports about {market_total:,} matching ads for the broadest query." if market_total else ".")))
    )
    if d["n_dated"]:
        out.append(Insight(dimension="demand", confidence=S.confidence(d["n_dated"], 50, 15), postings_count=d["n_dated"], finding=(
            f"{d['share_last_7d']:.0%} of postings were published in the last 7 days (median age {d['median_age_days']} days).")))
    if d["top_employers"]:
        tops = ", ".join(f"{e['name']} ({e['postings']})" for e in d["top_employers"])
        out.append(Insight(dimension="demand", confidence=S.confidence(n, 50, 15), postings_count=n, finding=(
            f"Top hiring employers: {tops}. The top 5 hold {d['top5_share']:.0%} of postings across {d['distinct_employers']} employers.")))
    k = sal["n_disclosed"]
    out.append(Insight(dimension="compensation", confidence=S.confidence(n, 50, 15), postings_count=n, finding=(
        f"{sal['disclosure_share']:.0%} of relevant postings show an advertised salary ({k}/{n})"
        + (f"; {sal['n_predicted_excluded']} more had only Adzuna-estimated pay, excluded." if sal["n_predicted_excluded"] else "."))))
    if k:
        out.append(Insight(dimension="compensation", confidence=S.confidence(k, 30, 10), postings_count=k, finding=(
            f"Advertised pay: median {S.fmt_money(sal['median'], cur)} per year, middle 50% "
            f"{S.fmt_money(sal['p25'], cur)} to {S.fmt_money(sal['p75'], cur)} (midpoints of posted ranges, annualised).")))
    if st["skills"]:
        b = st["skills_basis"]
        tops = ", ".join(f"{s['skill']} ({s['postings']}, {s['postings'] / b:.0%})" for s in st["skills"][:8])
        conf = S.confidence(b, 50, 15)
        conf = "Medium" if conf == "High" else conf  # descriptions are truncated snippets: undercounts likely
        out.append(Insight(dimension="skills", confidence=conf, postings_count=b, finding=(
            f"Most requested skills, counted once per posting: {tops}. Based on description snippets, so true shares are likely higher.")))
    mix = {k: v for k, v in st["seniority_mix"].items() if k != "unknown"}
    if mix:
        total = sum(mix.values())
        txt = ", ".join(f"{k} {v / total:.0%}" for k, v in sorted(mix.items(), key=lambda x: -x[1]))
        out.append(Insight(dimension="other", confidence=S.confidence(total, 50, 15), postings_count=total,
                           finding=f"Seniority mix where stated ({total} postings): {txt}."))
    return out


def write_brief(state: ScoutState) -> dict:
    st, plan, parsed = state["stats"], state["plan"], state["parsed"]
    insights = _insights(st, plan, state.get("market_total", 0))
    top_skills = [s["skill"] for s in st["skills"]]
    sal, n = st["salary"], st["demand"]["n_relevant"]
    warnings = list(state.get("warnings") or [])
    if n < plan["min_postings"]:
        warnings.append(f"Only {n} relevant postings after {state.get('fetch_attempts', 1)} fetch attempts "
                        f"(target at least {plan['min_postings']}): treat figures as directional.")
    if parsed.get("currency") and parsed["currency"].upper() != st["currency"]:
        warnings.append(f"Asked for {parsed['currency']}, but postings are in {st['currency']}; no FX conversion applied.")
    if parsed.get("work_mode") in ("remote", "hybrid"):
        warnings.append(f"Adzuna has no {parsed['work_mode']} filter; postings are not filtered by work mode.")

    try:
        nar = call_structured(BriefNarrative, [SystemMessage(NARRATIVE_SYSTEM), HumanMessage(json.dumps({
            "request": parsed, "insights": [i.finding for i in insights], "top_skills": top_skills[:12],
            "salary_band": [sal["p25"], sal["p75"], st["currency"]], "postings": n,
        }))])
    except StructuredOutputError as e:
        warnings.append(f"Narrative model failed ({e}); used a template summary")
        nar = BriefNarrative(summary=insights[0].finding, recommended_title=parsed.get("role") or "",
                             lead_skills=top_skills[:5], outlook="Competitive",
                             outlook_reason="Model unavailable; defaulted to Competitive pending review.")
    allowed = {s.lower(): s for s in top_skills}
    lead = [allowed[s.lower()] for s in nar.lead_skills if s.lower() in allowed] or top_skills[:5]

    band = None
    if sal["n_disclosed"] >= 5 and sal["p25"] and sal["p75"]:
        band = SalaryBand(low=sal["p25"], high=sal["p75"], currency=st["currency"],
                          basis=f"middle 50% of {sal['n_disclosed']} advertised salaries")
    else:
        warnings.append("Fewer than 5 postings show pay: no salary band recommended.")

    brief = MarketBrief(
        role=parsed.get("role") or state["request"],
        location=(parsed.get("location") or plan["where"] or plan["country_code"].upper()),
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        summary=nar.summary,
        insights=insights,
        recommendations=Recommendations(job_title=nar.recommended_title, salary_band=band, lead_skills=lead[:6]),
        hiring_outlook=HiringOutlook(rating=nar.outlook, reason=nar.outlook_reason),
        run_notes=RunNotes(
            questions_and_answers=[QA(**c) for c in state.get("clarifications") or []],
            search_queries=state.get("queries") or [],
            fetch_attempts=state.get("fetch_attempts", 0),
            postings_fetched=len(state.get("postings") or []),
            postings_analysed=st["n_analysed"],
            assumptions=state.get("assumptions") or [],
            warnings=list(dict.fromkeys(warnings)),
        ),
        evidence=st["evidence"],
    )
    data = brief.model_dump()
    return {"brief": data, "brief_markdown": render_markdown(data)}
