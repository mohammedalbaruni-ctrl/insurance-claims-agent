import pytest
from pydantic import ValidationError

from app import store
from app.redact import redact


def test_search_returns_cited_text(tools):
    out = tools["search_policy_documents"].invoke({"query": "baggage delayed 12 hours", "product": "TRAVEL"})
    assert "[source: travel.md > Baggage]" in out
    assert "EUR 200" in out


def test_claim_status_found_and_missing(tools):
    assert "IN_REVIEW" in tools["get_claim_status"].invoke({"claim_id": "CLM-2001"})
    assert "No claim found" in tools["get_claim_status"].invoke({"claim_id": "CLM-9999"})


def test_claim_id_format_is_validated(tools):
    with pytest.raises(ValidationError):
        tools["get_claim_status"].invoke({"claim_id": "1; DROP TABLE claims"})


def test_open_claim_writes_to_db(tools, conn):
    out = tools["open_claim"].invoke(
        {"policy_number": "POL-1002", "description": "Hail broke two skylights on 28 Nov", "amount_eur": 900}
    )
    assert "opened" in out
    new_id = out.split()[1]
    assert store.get_claim(conn, new_id)["status"] == "OPEN"


def test_open_claim_rejects_expired_and_unknown_policies(tools):
    expired = tools["open_claim"].invoke(
        {"policy_number": "POL-0999", "description": "Scratched door in a car park", "amount_eur": 400}
    )
    assert "not active" in expired
    unknown = tools["open_claim"].invoke(
        {"policy_number": "POL-4242", "description": "Scratched door in a car park", "amount_eur": 400}
    )
    assert "does not exist" in unknown


def test_open_claim_validates_amount(tools):
    with pytest.raises(ValidationError):
        tools["open_claim"].invoke({"policy_number": "POL-1001", "description": "Something happened here", "amount_eur": -5})


def test_redact_masks_personal_data():
    text = "I'm mario.rossi@mail.it, +39 333 123 4567, CF RSSMRA85T10A562S, IBAN IT60X0542811101000000123456"
    out = redact(text)
    for secret in ("mario.rossi", "333 123", "RSSMRA85T10A562S", "IT60X054"):
        assert secret not in out
    assert "[EMAIL]" in out and "[PHONE]" in out and "[CF]" in out and "[IBAN]" in out
