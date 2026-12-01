"""Tools the agent can call.

Each tool validates its inputs with a Pydantic schema before touching the
database, and returns plain text the model can read. Write actions (open_claim)
check business rules in code; the model is never trusted to enforce them.
"""
import logging
import sqlite3

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app import store
from app.observability import span
from app.retriever import Retriever

log = logging.getLogger(__name__)


class SearchArgs(BaseModel):
    query: str = Field(description="What to look up in the policy wordings, in plain words")
    product: str | None = Field(default=None, description="Optional filter: MOTOR, HOME or TRAVEL")


class ClaimStatusArgs(BaseModel):
    claim_id: str = Field(pattern=r"^CLM-\d{4}$", description="Claim id, e.g. CLM-2001")


class OpenClaimArgs(BaseModel):
    policy_number: str = Field(pattern=r"^POL-\d{4}$", description="Policy number, e.g. POL-1001")
    description: str = Field(min_length=10, max_length=500, description="What happened, when and where")
    amount_eur: float = Field(ge=0, le=1_000_000, description="Estimated loss in EUR")


def make_tools(conn: sqlite3.Connection, retriever: Retriever, top_k: int = 3) -> list[StructuredTool]:
    def search_policy_documents(query: str, product: str | None = None) -> str:
        with span(log, "tool.search_policy_documents", product=product or "ANY"):
            hits = retriever.search(query, k=top_k, product=product)
        if not hits:
            return "No relevant policy text found."
        return "\n\n".join(f"[source: {h.citation}]\n{h.chunk['text']}" for h in hits)

    def get_claim_status(claim_id: str) -> str:
        with span(log, "tool.get_claim_status", claim_id=claim_id):
            claim = store.get_claim(conn, claim_id)
        if not claim:
            return f"No claim found with id {claim_id}."
        return (
            f"Claim {claim['claim_id']} on policy {claim['policy_number']} ({claim['product']}): "
            f"status {claim['status']}, opened {claim['opened_at'][:10]}, "
            f"amount EUR {claim['amount_eur']:.2f}. Description: {claim['description']}"
        )

    def open_claim(policy_number: str, description: str, amount_eur: float) -> str:
        with span(log, "tool.open_claim", policy_number=policy_number):
            policy = store.get_policy(conn, policy_number)
            if not policy:
                return f"Cannot open claim: policy {policy_number} does not exist."
            if not store.is_active(policy):
                return f"Cannot open claim: policy {policy_number} is not active (ended {policy['end_date']})."
            claim_id = store.insert_claim(conn, policy_number, description, amount_eur)
        return f"Claim {claim_id} opened on policy {policy_number} ({policy['product']}) with status OPEN."

    return [
        StructuredTool.from_function(
            search_policy_documents, args_schema=SearchArgs,
            description="Search the insurance policy wordings (coverage, deductibles, exclusions, claim procedures). Always use this before answering a coverage question.",
        ),
        StructuredTool.from_function(
            get_claim_status, args_schema=ClaimStatusArgs,
            description="Look up the current status of an existing claim by claim id.",
        ),
        StructuredTool.from_function(
            open_claim, args_schema=OpenClaimArgs,
            description="Open a new claim. Only call this when the user has clearly asked to open a claim and has given the policy number, a description and an amount.",
        ),
    ]
