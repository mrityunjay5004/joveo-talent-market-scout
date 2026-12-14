"""Interactive CLI runner for the Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from langgraph.types import Command

from talent_scout.graph import build_graph


def run_cli(
    role: str,
    location: str,
    seniority: str | None = None,
    work_mode: str = "any",
    currency: str | None = None,
    output_dir: str | None = None,
) -> dict:
    """Execute the Talent Market Scout graph in the terminal with HITL support."""
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "role": role,
        "location": location,
        "seniority": seniority,
        "work_mode": work_mode,
        "target_currency": currency,
    }

    result = graph.invoke(initial_state, config=config)

    if "__interrupt__" in result and result["__interrupt__"]:
        payload = result["__interrupt__"][0].value
        print("\n[PAUSE] Clarification needed:")
        print(f"Reason: {payload.get('reason')}")
        questions = payload.get("questions", [])
        answers = []
        for idx, q in enumerate(questions, start=1):
            ans = input(f"  Q{idx}. {q}\n  Your answer: ").strip()
            answers.append(f"{q}: {ans or 'No preference'}")
        result = graph.invoke(Command(resume=" | ".join(answers)), config=config)

    md_brief = result.get("markdown_brief", "")
    print("\n" + md_brief)

    if output_dir and result.get("market_brief") is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "brief.md").write_text(md_brief, encoding="utf-8")
        (out_path / "brief.json").write_text(
            json.dumps(result["market_brief"].model_dump(), indent=2, default=str),
            encoding="utf-8",
        )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("--role", required=True, help="Target job role")
    parser.add_argument("--location", required=True, help="Target location")
    parser.add_argument("--seniority", default=None, help="Optional seniority")
    parser.add_argument("--work-mode", default="any", choices=["any", "remote", "hybrid", "on-site"])
    parser.add_argument("--currency", default=None, help="Target currency (e.g. USD, INR)")
    parser.add_argument("--output-dir", default=None, help="Directory to save brief.md and brief.json")
    args = parser.parse_args()

    run_cli(
        role=args.role,
        location=args.location,
        seniority=args.seniority,
        work_mode=args.work_mode,
        currency=args.currency,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
