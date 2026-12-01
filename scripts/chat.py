"""Chat with the agent in the terminal (needs Ollama running).

Run: python -m scripts.chat
Shows which tools the agent called on each turn. Type 'exit' to quit.
"""
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app import store
from app.agent import build_agent
from app.config import get_settings
from app.ingest import run as ingest
from app.llm import get_chat_model
from app.retriever import build_retriever
from app.tools import make_tools


def main() -> None:
    settings = get_settings()
    conn = store.connect(settings.db_path)
    if not store.load_chunks(conn):
        ingest(settings)
    tools = make_tools(conn, build_retriever(settings, store.load_chunks(conn)), settings.top_k)
    agent = build_agent(get_chat_model(settings), tools)
    config = {"configurable": {"thread_id": "terminal"}, "recursion_limit": settings.max_agent_steps * 2}

    print("Insurance claims assistant (fictional insurer). Type 'exit' to quit.\n")
    while (text := input("you> ").strip()).lower() not in {"exit", "quit"}:
        if not text:
            continue
        before = len(agent.get_state(config).values.get("messages", []))
        out = agent.invoke({"messages": [HumanMessage(text)]}, config)
        new = out["messages"][before:]
        used = [m.name for m in new if isinstance(m, ToolMessage)]
        if used:
            print(f"  (tools: {', '.join(used)})")
        print(f"bot> {next(m.content for m in reversed(new) if isinstance(m, AIMessage))}\n")


if __name__ == "__main__":
    main()
