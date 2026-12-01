"""REST API.

    GET  /health               liveness check (no auth)
    POST /chat                 one conversation turn with the agent
    GET  /claims/{claim_id}    direct claim lookup (no LLM involved)

Run: uvicorn app.api:app --reload
"""
import logging
import secrets
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from app import store
from app.agent import build_agent
from app.config import Settings, get_settings
from app.observability import request_id_var, setup_logging, span
from app.retriever import build_retriever
from app.tools import make_tools

log = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[\w-]+$")
    message: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    answer: str
    tools_used: list[str]
    sources: list[str]
    request_id: str


def create_app(settings: Settings | None = None, llm=None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level)

    conn = store.connect(settings.db_path)
    store.seed(conn)
    chunks = store.load_chunks(conn)
    if not chunks:
        from app.ingest import run as ingest

        ingest(settings)
        chunks = store.load_chunks(conn)
    retriever = build_retriever(settings, chunks)
    tools = make_tools(conn, retriever, settings.top_k)
    if llm is None:
        from app.llm import get_chat_model

        llm = get_chat_model(settings)
    agent = build_agent(llm, tools)

    if not settings.api_key.get_secret_value():
        log.warning("ICA_API_KEY is not set: API running WITHOUT authentication (dev only)")

    app = FastAPI(title="Insurance Claims Agent", version="0.1.0")

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        token = request_id_var.set(rid)
        try:
            with span(log, "http", method=request.method, path=request.url.path):
                response = await call_next(request)
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            request_id_var.reset(token)

    def require_api_key(x_api_key: str = Header(default="")):
        expected = settings.api_key.get_secret_value()
        if expected and not secrets.compare_digest(x_api_key, expected):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    @app.get("/health")
    def health():
        return {"status": "ok", "chunks": len(chunks), "retriever": settings.retriever}

    @app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
    def chat(req: ChatRequest):
        config = {"configurable": {"thread_id": req.session_id}, "recursion_limit": settings.max_agent_steps * 2}
        before = len(agent.get_state(config).values.get("messages", []))
        try:
            result = agent.invoke({"messages": [HumanMessage(req.message)]}, config)
        except Exception as exc:  # model down, step limit hit, ...
            log.exception("agent failed")
            raise HTTPException(status_code=503, detail="The assistant is unavailable right now.") from exc

        new = result["messages"][before:]
        tools_used = [m.name for m in new if isinstance(m, ToolMessage)]
        sources = sorted({
            line[len("[source: "):-1]
            for m in new if isinstance(m, ToolMessage) and m.name == "search_policy_documents"
            for line in str(m.content).splitlines() if line.startswith("[source: ")
        })
        final = next((m for m in reversed(new) if isinstance(m, AIMessage)), None)
        return ChatResponse(
            answer=str(final.content) if final else "",
            tools_used=tools_used,
            sources=sources,
            request_id=request_id_var.get(),
        )

    @app.get("/claims/{claim_id}", dependencies=[Depends(require_api_key)])
    def claim(claim_id: str):
        found = store.get_claim(conn, claim_id)
        if not found:
            raise HTTPException(status_code=404, detail="Claim not found")
        return found

    return app


def __getattr__(name: str):
    # `uvicorn app.api:app` builds the app lazily, so importing this module in tests
    # does not try to reach Ollama.
    if name == "app":
        return create_app()
    raise AttributeError(name)
