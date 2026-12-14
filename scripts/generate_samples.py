"""Generate the two required sample runs in samples/ using live APIs."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from talent_scout.graph import build_graph  # noqa: E402


def save_run(out_dir: Path, result: dict, qa: dict | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    brief = result["market_brief"]
    (out_dir / "brief.md").write_text(result["markdown_brief"], encoding="utf-8")
    (out_dir / "brief.json").write_text(
        json.dumps(brief.model_dump(), indent=2, default=str),
        encoding="utf-8",
    )
    (out_dir / "clarification_qa.json").write_text(
        json.dumps(qa or {"questions": [], "answer": None}, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    samples_dir = ROOT_DIR / "samples"

    # 1. Clear request: Data Analyst, Bangalore
    graph_clear = build_graph()
    res_clear = graph_clear.invoke(
        {"role": "Data Analyst", "location": "Bangalore"},
        config={"configurable": {"thread_id": f"sample-clear-{uuid.uuid4()}"}},
    )
    save_run(samples_dir / "clear_data_analyst_bangalore", res_clear)
    print("Saved samples/clear_data_analyst_bangalore")

    # 2. Ambiguous request: Engineer, Texas
    graph_amb = build_graph()
    cfg_amb = {"configurable": {"thread_id": f"sample-ambiguous-{uuid.uuid4()}"}}
    paused = graph_amb.invoke({"role": "Engineer", "location": "Texas"}, config=cfg_amb)
    questions = []
    answer = "Software Engineer (Backend Python) in Austin, Texas"
    if "__interrupt__" in paused and paused["__interrupt__"]:
        questions = paused["__interrupt__"][0].value.get("questions", [])
        res_amb = graph_amb.invoke(Command(resume=answer), config=cfg_amb)
    else:
        res_amb = paused

    save_run(
        samples_dir / "ambiguous_engineer_texas",
        res_amb,
        qa={"questions": questions, "answer": answer},
    )
    print("Saved samples/ambiguous_engineer_texas")


if __name__ == "__main__":
    main()
