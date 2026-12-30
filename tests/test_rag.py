"""Tests for both flows. Run: python -m pytest -q   (or python -m unittest)"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.chunker import chunk_document          # noqa: E402
from app.models import Document, JobStatus      # noqa: E402
from app.parser import parse_bytes              # noqa: E402
from app.service import RagService              # noqa: E402

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "policies")


def fresh_service() -> RagService:
    svc = RagService()
    svc.load_sample_policies(SAMPLE_DIR)
    return svc


class TestFlow1PrepareDocuments(unittest.TestCase):
    def test_sample_policies_indexed_with_done_jobs(self):
        svc = fresh_service()
        self.assertEqual(len(svc.list_documents()), 4)
        self.assertTrue(all(j.status == JobStatus.DONE for j in svc.jobs))
        self.assertGreater(svc.index.stats()["chunks_indexed"], 8)

    def test_chunker_keeps_section_for_citations(self):
        doc = Document(title="Leave Policy",
                       content="# Leave Policy\n\n## Sick Leave\nYou get 10 days.")
        chunks = chunk_document(doc)
        self.assertEqual(chunks[0].section, "Sick Leave")

    def test_parser_rejects_unknown_type(self):
        with self.assertRaises(ValueError):
            parse_bytes("policy.exe", b"nope")

    def test_update_reindexes_new_text_only(self):
        svc = fresh_service()
        doc = next(d for d in svc.list_documents() if d.title == "Leave Policy")
        svc.update_document(doc.id, "# Leave Policy\n\n## Annual Leave\n"
                                    "Every employee receives 25 days of annual leave.")
        answer = svc.ask("How many days of annual leave do I get?")
        self.assertIn("25 days", answer.answer)
        self.assertNotIn("20 days", answer.answer)
        self.assertEqual(doc.version, 2)

    def test_withdrawn_policy_is_never_cited(self):
        svc = fresh_service()
        doc = next(d for d in svc.list_documents() if d.title == "Travel Policy")
        _, job = svc.withdraw_document(doc.id)
        self.assertEqual(job.action, "withdrawn")
        answer = svc.ask("What is the daily travel allowance?")
        self.assertNotIn("Travel Policy", [c.document_title for c in answer.citations])
        self.assertNotIn("6,000", answer.answer)


class TestFlow2AnswerQuestion(unittest.TestCase):
    def test_annual_leave_answer_is_grounded_and_cited(self):
        answer = fresh_service().ask("How many days of annual leave do I get?")
        self.assertTrue(answer.grounded)
        self.assertIn("20 days", answer.answer)
        self.assertEqual(answer.citations[0].document_title, "Leave Policy")

    def test_expense_receipt_rule(self):
        answer = fresh_service().ask("Within how many days must I submit expenses with a receipt?")
        self.assertTrue(answer.grounded)
        self.assertIn("30 days", answer.answer)

    def test_maternity_leave(self):
        answer = fresh_service().ask("How long is maternity leave?")
        self.assertIn("12 weeks", answer.answer)

    def test_unknown_topic_refuses_to_guess(self):
        answer = fresh_service().ask("What is the company stock option vesting schedule?")
        self.assertFalse(answer.grounded)
        self.assertEqual(answer.citations, [])

    def test_every_citation_has_excerpt_and_score(self):
        answer = fresh_service().ask("Who approves expenses above PKR 50,000?")
        self.assertTrue(answer.citations)
        for c in answer.citations:
            self.assertTrue(c.excerpt)
            self.assertGreater(c.score, 0)


if __name__ == "__main__":
    unittest.main()
