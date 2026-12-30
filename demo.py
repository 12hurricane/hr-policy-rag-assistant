"""Quick demo without the API server:  python demo.py

Walks the inaraX Part 5 scenarios: carryover question, HR revises the
leave policy (new version, old retired), a question right after the
update, and a contractor asking about the restricted bonus policy.
"""
import os

from app.service import RagService

svc = RagService()
n = svc.load_sample_policies(os.path.join(os.path.dirname(__file__), "data", "policies"))
print(f"Flow 1: indexed {n} policies, {svc.index.stats()}")


def show(question: str, role: str = "employee") -> None:
    result = svc.ask(question, role=role)
    print(f"\nQ ({role}): {question}\nA: {result.answer}")


show("How many leave days can I carry into next year?")

# HR revises the leave policy: carryover limit 5 -> 8 days (v1 retired).
leave = next(d for d in svc.list_documents() if d.title == "Leave Policy")
svc.update_document(leave.id, leave.content.replace(
    "carry over up to 5 unused", "carry over up to 8 unused").replace(
    "above the 5-day carryover limit", "above the 8-day carryover limit"))
print(f"\nHR revised Leave Policy -> v{leave.version} "
      f"(retired: {leave.retired_versions})")

show("How many leave days can I carry into next year?")
show("What is the employee annual bonus percentage?", role="contractor")
show("What is the employee annual bonus percentage?", role="employee")
show("What is the company stock option vesting schedule?")

print("\nQuery log:")
for entry in svc.query_log:
    sources = ", ".join(
        f"{s['document_title']} v{s['version']}/{s['section']}"
        for s in entry.sources) or "no permitted source"
    print(f"- [{entry.role}] {entry.question} -> {sources}")
