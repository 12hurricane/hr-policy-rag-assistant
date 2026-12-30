"""Part 5 tests: versioning, access rules, reranking, prompt, query log.

Scenarios mirror the inaraX lesson: HR revises the leave policy, an
employee asks about carryover right after the update, and a contractor
asks about a restricted policy.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.models import Citation                # noqa: E402
from app.prompt import build_prompt            # noqa: E402
from app.service import RagService             # noqa: E402

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "policies")


def fresh_service() -> RagService:
    svc = RagService()
    svc.load_sample_policies(SAMPLE_DIR)
    return svc


LEAVE_V2 = """# Leave Policy

## Annual Leave
Every full-time employee receives 20 days of paid annual leave per year.

## Leave Carryover
Employees may carry over up to 8 unused annual leave days into the next year.
Carried-over leave must be used by 31 March, after which it expires.
"""


class TestVersioning(unittest.TestCase):
    def test_update_increments_version_and_retires_old(self):
        svc = fresh_service()
        doc = next(d for d in svc.list_documents() if d.title == "Leave Policy")
        self.assertEqual((doc.version, doc.retired_versions), (1, []))
        _, job = svc.update_document(doc.id, LEAVE_V2)
        self.assertEqual(doc.version, 2)
        self.assertEqual(doc.retired_versions, [1])
        self.assertEqual(job.version, 2)
        # A second revision retires v2 as well (lesson: v3 replaces v2).
        svc.update_document(doc.id, LEAVE_V2.replace("up to 8", "up to 10"))
        self.assertEqual(doc.version, 3)
        self.assertEqual(doc.retired_versions, [1, 2])

    def test_question_right_after_update_uses_new_version_only(self):
        svc = fresh_service()
        doc = next(d for d in svc.list_documents() if d.title == "Leave Policy")
        svc.update_document(doc.id, LEAVE_V2)   # carryover 5 -> 8 days
        answer = svc.ask("How many leave days can I carry into next year?")
        self.assertTrue(answer.grounded)
        self.assertIn("8 unused", answer.answer)
        self.assertNotIn("up to 5", answer.answer)
        self.assertEqual(answer.citations[0].version, 2)
        self.assertIn("Leave Policy v2", answer.answer)

    def test_withdraw_retires_current_version(self):
        svc = fresh_service()
        doc = next(d for d in svc.list_documents() if d.title == "Travel Policy")
        svc.withdraw_document(doc.id)
        self.assertEqual(doc.retired_versions, [1])
        self.assertEqual(doc.version, 1)


class TestAccessRules(unittest.TestCase):
    def test_contractor_cannot_retrieve_restricted_bonus_policy(self):
        answer = fresh_service().ask(
            "What is the employee annual bonus percentage?", role="contractor")
        self.assertFalse(answer.grounded)
        self.assertEqual(answer.citations, [])
        self.assertNotIn("15%", answer.answer)
        self.assertNotIn("Bonus Policy", answer.answer)

    def test_employee_manager_hr_can_retrieve_bonus_policy(self):
        for role in ("employee", "manager", "hr"):
            answer = fresh_service().ask(
                "What is the employee annual bonus percentage?", role=role)
            self.assertTrue(answer.grounded, role)
            self.assertIn("15%", answer.answer)
            self.assertEqual(answer.citations[0].document_title, "Bonus Policy")

    def test_unrestricted_policy_open_to_contractor(self):
        answer = fresh_service().ask(
            "How many days of annual leave do I get?", role="contractor")
        self.assertTrue(answer.grounded)

    def test_unknown_role_rejected(self):
        with self.assertRaises(ValueError):
            fresh_service().ask("How many leave days?", role="ceo")
        with self.assertRaises(ValueError):
            fresh_service().add_document("X", "# X\n\nText.", allowed_roles=["ceo"])


class TestRerankingPromptAndLog(unittest.TestCase):
    def test_carryover_section_reranked_first(self):
        answer = fresh_service().ask(
            "How many leave days can I carry into next year?")
        self.assertTrue(answer.grounded)
        self.assertEqual(answer.citations[0].section, "Leave Carryover")
        self.assertIn("carry over up to 5", answer.answer)
        self.assertGreater(answer.citations[0].rerank_score, 0)

    def test_prompt_builder_combines_instructions_question_passages(self):
        citation = Citation("doc_1", "Leave Policy", "Leave Carryover",
                            "Carry over up to 5 days.", score=0.5, version=3)
        prompt = build_prompt("How many days can I carry over?", [citation])
        self.assertIn("ONLY the policy passages", prompt.system)
        self.assertIn("Leave Policy v3", prompt.user)
        self.assertIn("section: Leave Carryover", prompt.user)
        self.assertIn("Question: How many days can I carry over?", prompt.user)
        self.assertEqual([m["role"] for m in prompt.messages()],
                         ["system", "user"])

    def test_query_log_records_sources_with_versions(self):
        svc = fresh_service()
        answer = svc.ask("How many leave days can I carry into next year?")
        self.assertEqual(len(svc.query_log), 1)
        entry = svc.query_log[-1]
        self.assertEqual(entry.id, answer.query_log_id)
        self.assertEqual(entry.role, "employee")
        self.assertTrue(entry.grounded)
        self.assertEqual(entry.sources[0]["document_title"], "Leave Policy")
        self.assertEqual(entry.sources[0]["section"], "Leave Carryover")
        self.assertEqual(entry.sources[0]["version"], 1)

    def test_query_log_records_no_permitted_source(self):
        svc = fresh_service()
        svc.ask("What is the employee annual bonus percentage?",
                role="contractor")
        entry = svc.query_log[-1]
        self.assertEqual(entry.role, "contractor")
        self.assertFalse(entry.grounded)
        self.assertEqual(entry.sources, [])


if __name__ == "__main__":
    unittest.main()
