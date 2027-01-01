"""Contract used by the invoice-agent's check_policy tool.

The agent POSTs this exact question to /ask as role=manager and only
creates a draft when the answer is grounded with citations. This test
pins that contract against the sample policies (service level, no HTTP).
"""
import os

from app.service import RagService

QUESTION = ("What are the expense approval limits, receipt requirements, "
            "and who can approve an expense claim?")


def _service():
    s = RagService()
    s.load_sample_policies(os.path.join(os.path.dirname(__file__), "..", "data", "policies"))
    return s


def test_invoice_agent_policy_question_is_grounded_and_cited():
    a = _service().ask(QUESTION, role="manager")
    assert a.grounded and a.citations
    top = a.citations[0]
    assert top.document_title == "Expenses Policy"
    assert top.section == "Approval Limits"
    assert top.version == 1
    assert "50,000" in a.answer


def test_policy_answer_is_logged_for_audit():
    s = _service()
    a = s.ask(QUESTION, role="manager")
    assert a.query_log_id
    assert s.query_log[-1].sources[0]["document_title"] == "Expenses Policy"
