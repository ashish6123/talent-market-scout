"""Render the MarketBrief JSON as Markdown."""
from __future__ import annotations

from .stats import fmt_money

BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "⚪ Low"}


def render_markdown(b: dict) -> str:
    rec, out, notes = b["recommendations"], b["hiring_outlook"], b["run_notes"]
    lines = [
        f"# Talent market brief: {b['role']}, {b['location']}",
        f"_Generated {b['generated_at']} from live Adzuna postings._",
        "",
        "## Summary",
        b["summary"],
        "",
        f"## Hiring outlook: **{out['rating']}**",
        out["reason"],
        "",
        "## Insights",
        "| Area | Finding | Confidence | Postings |",
        "|---|---|---|---|",
    ]
    for i in b["insights"]:
        lines.append(f"| {i['dimension']} | {i['finding']} | {BADGE[i['confidence']]} | {i['postings_count']} |")
    band = rec["salary_band"]
    band_txt = (f"{fmt_money(band['low'], band['currency'])} to {fmt_money(band['high'], band['currency'])} per year "
                f"({band['basis']})") if band else "Not enough salary data to recommend a band."
    lines += [
        "",
        "## Recommendations",
        f"- **Job title:** {rec['job_title']}",
        f"- **Salary band:** {band_txt}",
        f"- **Lead the JD with:** {', '.join(rec['lead_skills']) or 'n/a'}",
        "",
        "## Run notes",
        f"- Fetch attempts: {notes['fetch_attempts']} · postings fetched: {notes['postings_fetched']} · analysed: {notes['postings_analysed']}",
    ]
    if notes["questions_and_answers"]:
        lines.append("- Clarifying questions:")
        lines += [f"  - Q: {qa['question']}  \n    A: {qa['answer']}" for qa in notes["questions_and_answers"]]
    else:
        lines.append("- Clarifying questions: none (request was clear)")
    lines.append("- Search queries: " + ("; ".join(f"`{q}`" for q in notes["search_queries"]) or "none"))
    for title, items in (("Assumptions", notes["assumptions"]), ("Warnings", notes["warnings"])):
        if items:
            lines.append(f"- {title}:")
            lines += [f"  - {x}" for x in items]
    if b.get("evidence"):
        lines += ["", "## Sample postings behind the numbers"] + [f"- {u}" for u in b["evidence"]]
    lines += ["", "_Confidence: High = 50+ postings behind the finding (30+ for pay), Medium = 15-49 (10-29 for pay), "
              "Low = fewer. Skill findings are capped at Medium because Adzuna returns description snippets._"]
    return "\n".join(lines) + "\n"
