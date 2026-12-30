"""Quick demo without the API server:  python demo.py"""
import os

from app.service import RagService

svc = RagService()
n = svc.load_sample_policies(os.path.join(os.path.dirname(__file__), "data", "policies"))
print(f"Flow 1: indexed {n} policies, {svc.index.stats()}")

for question in [
    "How many days of annual leave do I get?",
    "Who approves expenses above PKR 50,000?",
    "What happens when the fire alarm sounds?",
    "What is the company stock option vesting schedule?",
]:
    result = svc.ask(question)
    print(f"\nQ: {question}\nA: {result.answer}")
