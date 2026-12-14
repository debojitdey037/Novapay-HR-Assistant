"""python -m unittest discover -s tests -v   (runs in extractive mode)"""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rag  # noqa: E402
from main import QUESTIONS  # noqa: E402

os.environ.pop("LLM_API_KEY", None)


class AssessmentQuestions(unittest.TestCase):
    def check(self, index, page, *facts):
        result = rag.answer(QUESTIONS[index])
        self.assertEqual(result["sources"], [page])
        for fact in facts:
            self.assertIn(fact, result["answer"])

    def missing(self, index):
        self.assertEqual(rag.answer(QUESTIONS[index]), {"answer": "[not found]", "sources": []})

    def test_q1(self): self.check(0, 11, "12-month", "48 months", "25%")
    def test_q2(self): self.missing(1)
    def test_q3(self): self.check(2, 27, "$350 USD per night")
    def test_q4(self): self.check(3, 39, "6 weeks", "6 months")
    def test_q5(self): self.missing(4)


if __name__ == "__main__":
    unittest.main()
