"""The agent: a LangGraph state machine with tool calling and per-session memory.

    START -> agent --(tool calls?)--> tools -> agent -> ... -> END

- agent node: the LLM sees the conversation and decides to answer or call tools
- tools node: runs the requested tools and appends their results
- memory: a checkpointer stores each session's messages under its thread_id,
  so follow-up questions ("and what's the deductible for that?") work
- a step limit stops runaway loops
"""
import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.observability import span

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a claims assistant for a fictional insurance company.

Rules:
- For any question about coverage, limits, deductibles, exclusions or how to claim,
  call search_policy_documents first and answer ONLY from what it returns.
- Cite the source of each fact in brackets, e.g. [motor.md > Deductible].
- If the documents do not answer the question, say so. Do not guess amounts.
- Use get_claim_status for questions about an existing claim.
- Only call open_claim after the user explicitly asks to open a claim and has given
  a policy number, a description and an amount. If something is missing, ask for it.
- Never ask for or repeat personal data such as tax codes, IBANs or phone numbers.
- Keep answers short and plain."""


def build_agent(llm: BaseChatModel, tools: list, checkpointer=None):
    model = llm.bind_tools(tools)

    def agent_node(state: MessagesState):
        with span(log, "node.agent", messages=len(state["messages"])):
            reply = model.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
        if getattr(reply, "tool_calls", None):
            log.info("tool calls requested", extra={"fields": {"tools": [c["name"] for c in reply.tool_calls]}})
        return {"messages": [reply]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer or InMemorySaver())
