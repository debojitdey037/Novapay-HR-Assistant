"""Run Q1-Q5, or ask your own question:  python main.py "your question" """
import json
import sys

from rag import ROOT, answer, get_collection, mode

QUESTIONS = [
    "What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?",
    "Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?",
    "What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities?",
    "How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken?",
    "What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?",
]


def main():
    get_collection()
    if len(sys.argv) > 1:
        print(json.dumps(answer(" ".join(sys.argv[1:])), indent=2))
        return
    print(f"[mode] {mode()}\n")
    results = []
    for n, question in enumerate(QUESTIONS, start=1):
        result = answer(question)
        results.append({"id": f"Q{n}", "question": question, **result})
        print(f"Q{n}. {question}\n  answer : {result['answer']}\n  sources: {result['sources']}\n")
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
