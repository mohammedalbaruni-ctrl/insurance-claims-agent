"""End-to-end evaluation of the agent against a real local model (needs Ollama).

For each question it checks:
- tool:   did the agent call the expected tool?
- facts:  does the answer contain the required facts (amounts, statuses)?

Run: python -m scripts.eval_agent
Each case uses a fresh session and a throwaway copy of the database.
"""
import json
import shutil
import tempfile
import time
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app import store
from app.agent import build_agent
from app.config import get_settings
from app.ingest import run as ingest
from app.llm import get_chat_model
from app.retriever import build_retriever
from app.tools import make_tools

EVAL_FILE = Path(__file__).resolve().parent.parent / "data" / "eval" / "agent_eval.jsonl"


def main() -> None:
    settings = get_settings()
    tmp = Path(tempfile.mkdtemp())
    settings.db_path = tmp / "eval.db"
    ingest(settings)
    conn = store.connect(settings.db_path)
    tools = make_tools(conn, build_retriever(settings, store.load_chunks(conn)), settings.top_k)
    agent = build_agent(get_chat_model(settings), tools)

    rows = [json.loads(l) for l in EVAL_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    passed = 0
    for i, row in enumerate(rows):
        start = time.perf_counter()
        out = agent.invoke({"messages": [HumanMessage(row["question"])]},
                           {"configurable": {"thread_id": f"eval-{i}"}, "recursion_limit": 16})
        tools_used = [m.name for m in out["messages"] if isinstance(m, ToolMessage)]
        answer = next(m.content for m in reversed(out["messages"]) if isinstance(m, AIMessage))
        tool_ok = row["expected_tool"] in tools_used
        facts_ok = all(f.lower() in answer.lower() for f in row["must_include"])
        passed += tool_ok and facts_ok
        print(f"[{'PASS' if tool_ok and facts_ok else 'FAIL'}] {time.perf_counter() - start:5.1f}s  {row['question']}")
        if not (tool_ok and facts_ok):
            print(f"       tools={tools_used}  answer={answer[:200]!r}")
    print(f"\n{passed}/{len(rows)} passed")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
