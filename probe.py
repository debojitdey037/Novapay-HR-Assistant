"""Extra questions (not part of the assessment) to expose limitations."""
import json
from rag import answer

PROBES = [  # (question, page expected, or None for [not found])
    ("How long is the ESOP cliff for Band-3 engineers?", 11),
    ("What is the hotel cap per night in Tokyo?", 27),
    ("How much paternity leave do I get?", 39),
    ("Can dads take time off when a baby is born?", 39),
    ("How many weeks of paid maternity leave are full-time employees entitled to?", None),
    ("What is the hotel lodging reimbursement limit for Tier-2 international cities?", None),
    ("What is the ESOP vesting schedule for Band-2 engineers?", None),
    ("What is the daily meal allowance for business travel?", None),
    ("What is the capital of France?", None),
]

passed = 0
for question, expected in PROBES:
    result = answer(question)
    ok = result["sources"] == ([expected] if expected else [])
    passed += ok
    print(f"{'PASS' if ok else 'FAIL'} expected={expected} got={result['sources']} | {question}")
print(f"{passed}/{len(PROBES)} passed")
