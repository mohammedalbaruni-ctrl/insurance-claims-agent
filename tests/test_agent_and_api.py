"""Agent and API tests with a scripted model: they check the graph wiring
(tool routing, memory, step limit, auth) without needing a real LLM."""
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent import build_agent
from app.api import create_app
from app.llm import ScriptedChatModel


def tool_call(name, args, call_id="c1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def test_agent_calls_tool_then_answers(tools):
    llm = ScriptedChatModel(replies=[
        tool_call("search_policy_documents", {"query": "home deductible"}),
        AIMessage(content="The standard deductible is EUR 200 [home.md > Deductible]."),
    ])
    agent = build_agent(llm, list(tools.values()))
    out = agent.invoke({"messages": [HumanMessage("What's the home deductible?")]},
                       {"configurable": {"thread_id": "t1"}})
    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs[0].name == "search_policy_documents"
    assert "home.md > Deductible" in tool_msgs[0].content
    assert out["messages"][-1].content.startswith("The standard deductible")
    # the model's second call saw the tool result
    assert any(isinstance(m, ToolMessage) for m in llm.calls[1])


def test_agent_remembers_the_session(tools):
    llm = ScriptedChatModel(replies=[AIMessage(content="Hi!"), AIMessage(content="Sure.")])
    agent = build_agent(llm, list(tools.values()))
    cfg = {"configurable": {"thread_id": "same"}}
    agent.invoke({"messages": [HumanMessage("first")]}, cfg)
    agent.invoke({"messages": [HumanMessage("second")]}, cfg)
    seen = [m.content for m in llm.calls[1] if isinstance(m, HumanMessage)]
    assert seen == ["first", "second"]


def test_invalid_tool_args_are_reported_back_to_the_model(tools):
    llm = ScriptedChatModel(replies=[
        tool_call("get_claim_status", {"claim_id": "not-an-id"}),
        AIMessage(content="That claim id looks wrong, it should look like CLM-2001."),
    ])
    agent = build_agent(llm, list(tools.values()))
    out = agent.invoke({"messages": [HumanMessage("status of not-an-id?")]}, {"configurable": {"thread_id": "t"}})
    err = next(m for m in out["messages"] if isinstance(m, ToolMessage))
    assert err.status == "error"
    assert "CLM-2001" in out["messages"][-1].content


def make_client(settings, replies):
    return TestClient(create_app(settings, llm=ScriptedChatModel(replies=replies)))


def test_api_requires_key(settings):
    client = make_client(settings, [])
    assert client.get("/health").status_code == 200
    r = client.post("/chat", json={"session_id": "s1", "message": "hi"})
    assert r.status_code == 401
    assert client.get("/claims/CLM-2001", headers={"X-API-Key": "wrong"}).status_code == 401


def test_api_chat_returns_answer_tools_and_sources(settings):
    client = make_client(settings, [
        tool_call("search_policy_documents", {"query": "theft deductible car", "product": "MOTOR"}),
        AIMessage(content="10% with a minimum of EUR 250 [motor.md > Deductible]."),
    ])
    r = client.post("/chat", json={"session_id": "s1", "message": "Theft deductible?"},
                    headers={"X-API-Key": "test-key", "X-Request-ID": "req-123"})
    assert r.status_code == 200
    body = r.json()
    assert body["tools_used"] == ["search_policy_documents"]
    assert "motor.md > Deductible" in body["sources"]
    assert body["request_id"] == "req-123"
    assert r.headers["X-Request-ID"] == "req-123"


def test_api_validates_input(settings):
    client = make_client(settings, [])
    r = client.post("/chat", json={"session_id": "bad id!", "message": ""}, headers={"X-API-Key": "test-key"})
    assert r.status_code == 422


def test_api_claim_lookup(settings):
    client = make_client(settings, [])
    h = {"X-API-Key": "test-key"}
    assert client.get("/claims/CLM-2002", headers=h).json()["status"] == "APPROVED"
    assert client.get("/claims/CLM-9999", headers=h).status_code == 404


def test_api_returns_503_when_model_fails(settings):
    client = make_client(settings, [])  # no replies -> model raises
    r = client.post("/chat", json={"session_id": "s1", "message": "hi"}, headers={"X-API-Key": "test-key"})
    assert r.status_code == 503
