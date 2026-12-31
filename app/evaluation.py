"""Failure diagnosis + evaluation test set (inaraX Module 11).

When an answer is wrong, do not blame "the AI": check which part failed.
This module (a) maps each symptom to the likely part and usual fix, and
(b) runs a fixed eval set that measures SEARCH quality (was the right
passage retrieved?) separately from FAITHFULNESS (does the answer only
say what the retrieved passages say?), so a change can be checked for
regressions instead of eyeballed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# --- 1. Symptom -> likely part -> usual fix (the six lesson cards) ---
FAILURE_GUIDE = {
    "outdated_document": ("re-indexing job / document labels",
                          "remove old versions, filter by version/date"),
    "right_document_not_found": ("search or chunker",
                                 "add keyword/hybrid search, change chunk size"),
    "right_passage_wrong_answer": ("generation",
                                   "tighten instructions, stronger model"),
    "garbled_tables_or_scans": ("document parser",
                                "better parser/OCR for those file types"),
    "above_clearance_content": ("access control",
                                "fix labels/access control; treat as incident"),
    "invents_when_nothing_found": ("instructions",
                                   "tell it to say 'not found', never guess"),
}


def diagnose(symptom: str) -> tuple[str, str]:
    """Return (likely_part, usual_fix) for a known symptom key."""
    try:
        return FAILURE_GUIDE[symptom]
    except KeyError:
        raise ValueError(
            f"Unknown symptom: {symptom} (use: {', '.join(FAILURE_GUIDE)})"
        ) from None


def garbled_ratio(text: str) -> float:
    """Share of characters that look like parser/OCR damage.

    Replacement chars, control chars and long symbol runs mean tables or
    scans were parsed badly; clean policy text scores ~0.
    """
    if not text:
        return 1.0
    bad = sum(1 for ch in text
              if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\t"))
    bad += sum(len(m) for m in re.findall(r"[^\w\s.,;:!?()/'\"%\-]{4,}", text))
    return bad / len(text)


def is_garbled(text: str, threshold: float = 0.05) -> bool:
    return garbled_ratio(text) > threshold


def answer_numbers_supported(answer: str, excerpts: list[str]) -> bool:
    """Faithfulness check: every number/percent in the answer must appear
    in a retrieved excerpt. A number from nowhere = generation invented it,
    even if search retrieved the right passage."""
    supported = set(re.findall(r"\d+(?:\.\d+)?%?", " ".join(excerpts)))
    # Citation markers like [1] are not claims.
    claims = re.findall(r"\d+(?:\.\d+)?%?", re.sub(r"\[\d+\]", "", answer))
    # Version labels (v2) come from citation metadata, not the excerpt.
    claims = [c for c in claims
              if not re.search(rf"v{re.escape(c)}\b", answer)]
    return all(c in supported for c in claims)


# --- 2. Fixed eval set: search quality vs faithfulness, kept separate ---
@dataclass
class EvalCase:
    name: str
    question: str
    role: str = "employee"
    expect_grounded: bool = True
    expect_document: str = ""      # search quality: right document first
    expect_section: str = ""       # search quality: right section first
    expect_in_answer: tuple = ()   # faithfulness: must say this
    forbid_in_answer: tuple = ()   # faithfulness/access: must never say this


EVAL_CASES = [
    EvalCase("annual-leave", "How many days of annual leave do I get?",
             expect_document="Leave Policy", expect_section="Annual Leave",
             expect_in_answer=("20 days",)),
    EvalCase("carryover-rerank",
             "How many leave days can I carry into next year?",
             expect_document="Leave Policy", expect_section="Leave Carryover",
             expect_in_answer=("carry over up to 5",)),
    EvalCase("bonus-employee",
             "What is the employee annual bonus percentage?",
             expect_document="Bonus Policy", expect_in_answer=("15%",)),
    EvalCase("bonus-contractor-blocked",
             "What is the employee annual bonus percentage?",
             role="contractor", expect_grounded=False,
             forbid_in_answer=("15%", "Bonus Policy")),
    EvalCase("unknown-topic-refuses",
             "What is the company stock option vesting schedule?",
             expect_grounded=False),
    EvalCase("expenses",
             "Within how many days must expenses be submitted with a receipt?",
             expect_document="Expenses Policy",
             expect_section="Submitting Expenses",
             expect_in_answer=("30 days",)),
]


@dataclass
class EvalReport:
    cases: int = 0
    search_passed: int = 0
    faithfulness_passed: int = 0
    failures: list = field(default_factory=list)

    @property
    def search_accuracy(self) -> float:
        return self.search_passed / self.cases if self.cases else 0.0

    @property
    def faithfulness_accuracy(self) -> float:
        return self.faithfulness_passed / self.cases if self.cases else 0.0


def run_eval(service, cases=EVAL_CASES) -> EvalReport:
    """Run the eval set against a RagService; never raises on a bad case,
    records it under failures with the likely part to check first."""
    report = EvalReport(cases=len(cases))
    for case in cases:
        answer = service.ask(case.question, role=case.role)
        # Search quality: grounded as expected + right doc/section first.
        search_ok = answer.grounded == case.expect_grounded
        if search_ok and case.expect_grounded and case.expect_document:
            top = answer.citations[0] if answer.citations else None
            search_ok = bool(top) and top.document_title == case.expect_document
            if search_ok and case.expect_section:
                search_ok = top.section == case.expect_section
        # Faithfulness: required/forbidden text + no invented numbers.
        faith_ok = all(s in answer.answer for s in case.expect_in_answer)
        faith_ok &= all(s not in answer.answer for s in case.forbid_in_answer)
        if answer.grounded:
            faith_ok &= answer_numbers_supported(
                answer.answer, [c.excerpt for c in answer.citations])
        report.search_passed += search_ok
        report.faithfulness_passed += faith_ok
        if not (search_ok and faith_ok):
            symptom = ("above_clearance_content" if case.role == "contractor"
                       and answer.grounded else
                       "right_document_not_found" if not search_ok else
                       "right_passage_wrong_answer")
            part, fix = diagnose(symptom)
            report.failures.append(
                {"case": case.name, "search_ok": search_ok,
                 "faithfulness_ok": faith_ok,
                 "likely_part": part, "usual_fix": fix})
    return report
