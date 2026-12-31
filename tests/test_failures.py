"""Module 11 tests: failures and testing.

One test per lesson card (symptom -> part that must not fail), plus the
eval set measuring search quality separately from faithfulness.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.evaluation import (  # noqa: E402
    FAILURE_GUIDE, answer_numbers_supported, diagnose, is_garbled, run_eval,
)
from app.parser import parse_bytes  # noqa: E402
from app.service import RagService  # noqa: E402

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "policies")


def fresh_service() -> RagService:
    svc = RagService()
    svc.load_sample_policies(SAMPLE_DIR)
    return svc


class TestFailureCards(unittest.TestCase):
    def test_outdated_document_old_value_never_cited(self):
        svc = fresh_service()
        doc = next(d for d in svc.list_documents() if d.title == "Leave Policy")
        svc.update_document(doc.id, "# Leave Policy\n\n## Annual Leave\n"
                            "Every full-time employee receives 25 days of "
                            "paid annual leave per year.\n")
        answer = svc.ask("How many days of annual leave do I get?")
        self.assertIn("25 days", answer.answer)
        self.assertNotIn("20 days", answer.answer)
        self.assertEqual(answer.citations[0].version, 2)

    def test_right_document_is_found_and_ranked_first(self):
        # Search quality, isolated: right doc + section retrieved first.
        answer = fresh_service().ask(
            "How many leave days can I carry into next year?")
        self.assertEqual(answer.citations[0].document_title, "Leave Policy")
        self.assertEqual(answer.citations[0].section, "Leave Carryover")
        self.assertGreater(answer.citations[0].score, 0)

    def test_generation_is_faithful_no_invented_numbers(self):
        svc = fresh_service()
        for q in ("How many days of annual leave do I get?",
                  "What is the employee annual bonus percentage?"):
            answer = svc.ask(q)
            self.assertTrue(answer_numbers_supported(
                answer.answer, [c.excerpt for c in answer.citations]), q)
        # The checker itself catches an invented figure.
        self.assertFalse(answer_numbers_supported(
            "You get 99 days. [1]", ["You get 20 days."]))

    def test_garbled_parser_output_is_detected(self):
        clean = parse_bytes("policy.md", b"# Leave\n\n20 days per year.")
        self.assertFalse(is_garbled(clean))
        garbled = "L\ufffdeave |@@@###$$$%%%^^^&&&*** 2\ufffd days \x01\x02\x03"
        self.assertTrue(is_garbled(garbled))
        self.assertTrue(is_garbled(""))

    def test_above_clearance_content_never_reaches_contractor(self):
        svc = fresh_service()
        answer = svc.ask("What is the employee annual bonus percentage?",
                         role="contractor")
        self.assertFalse(answer.grounded)
        self.assertEqual(svc.query_log[-1].sources, [])  # incident trail

    def test_invents_nothing_when_nothing_found(self):
        answer = fresh_service().ask(
            "What is the company stock option vesting schedule?")
        self.assertFalse(answer.grounded)
        self.assertEqual(answer.citations, [])
        self.assertIn("could not find", answer.answer)

    def test_diagnose_maps_every_symptom_to_part_and_fix(self):
        self.assertEqual(len(FAILURE_GUIDE), 6)
        part, fix = diagnose("above_clearance_content")
        self.assertIn("access control", part)
        self.assertIn("incident", fix)
        with self.assertRaises(ValueError):
            diagnose("the_ai_is_bad")


class TestEvalSet(unittest.TestCase):
    def test_eval_set_search_and_faithfulness_both_pass(self):
        report = run_eval(fresh_service())
        self.assertEqual(report.failures, [])
        self.assertEqual(report.search_accuracy, 1.0)
        self.assertEqual(report.faithfulness_accuracy, 1.0)

    def test_eval_detects_regression_after_policy_change(self):
        # Change the rule without updating the eval expectation: the set
        # must flag it (that is what keeps quality measurable).
        svc = fresh_service()
        doc = next(d for d in svc.list_documents() if d.title == "Leave Policy")
        svc.update_document(doc.id, "# Leave Policy\n\n## Annual Leave\n"
                            "Every full-time employee receives 25 days of "
                            "paid annual leave per year.\n\n## Leave Carryover\n"
                            "Employees may carry over up to 5 unused days.\n")
        report = run_eval(svc)
        self.assertLess(report.faithfulness_accuracy, 1.0)
        failed = {f["case"] for f in report.failures}
        self.assertIn("annual-leave", failed)
        for f in report.failures:
            self.assertTrue(f["likely_part"] and f["usual_fix"])


if __name__ == "__main__":
    unittest.main()
