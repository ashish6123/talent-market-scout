"""Run the Talent Market Scout from the terminal.

    python cli.py "Data Analyst, Bangalore"
    python cli.py "Engineer, Texas" --review-plan
    python cli.py "Engineer, Texas" --answer "Software engineer" --answer "Austin" --save samples/engineer-texas
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from scout.graph import build_graph, default_store


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Talent Market Scout Agent")
    ap.add_argument("request", help='hiring request, e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--review-plan", action="store_true", help="pause to approve/edit the search plan")
    ap.add_argument("--answer", action="append", default=[], help="pre-supplied answers to clarifying questions, in order")
    ap.add_argument("--user", default="default", help="user id for remembered preferences")
    ap.add_argument("--save", help="folder to write brief.json, brief.md and transcript.json")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    graph = build_graph(store=default_store())
    config = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": args.user}}
    preset = list(args.answer)
    transcript: list[dict] = [{"request": args.request}]

    result = graph.invoke({"request": args.request, "review_plan": args.review_plan}, config)
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        if payload["kind"] == "clarify":
            print("\nThe agent needs a little more detail:")
            answers = []
            for q in payload["questions"]:
                if preset:
                    a = preset.pop(0)
                    print(f"  {q}\n  > {a}")
                else:
                    a = input(f"  {q}\n  > ")
                answers.append(a)
            transcript.append({"pause": "clarify", "questions": payload["questions"], "answers": answers})
            resume = answers
        else:
            print("\nProposed search plan:\n" + json.dumps(payload["plan"], indent=2))
            resume = input("Press Enter to approve, or paste JSON edits (e.g. {\"where\": \"Austin\"}): ").strip() or "approve"
            transcript.append({"pause": "approve_plan", "plan": payload["plan"], "response": resume})
        result = graph.invoke(Command(resume=resume), config)

    print("\n" + result["brief_markdown"])
    if args.save:
        out = Path(args.save)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(json.dumps(result["brief"], indent=2, ensure_ascii=False), encoding="utf-8")
        (out / "brief.md").write_text(result["brief_markdown"], encoding="utf-8")
        (out / "transcript.json").write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
