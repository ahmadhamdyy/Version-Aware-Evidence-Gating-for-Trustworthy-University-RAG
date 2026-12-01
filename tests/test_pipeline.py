import unittest

from unirag.evaluation import aggregate, score_answer
from unirag.io import load_benchmark, load_documents
from unirag.pipeline import RAGPipeline, get_system


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.documents = load_documents("data/documents.jsonl")
        cls.cases = load_benchmark("data/benchmark.jsonl")[:5]

    def test_gate_handles_all_four_states(self):
        pipeline = RAGPipeline(self.documents, get_system("hybrid_gate"))
        answers = [pipeline.answer(case) for case in self.cases]
        self.assertTrue(answers[0].answered)
        self.assertTrue(answers[1].answered)
        self.assertEqual(answers[2].gate_state, "stale")
        self.assertEqual(answers[3].gate_state, "insufficient")
        self.assertEqual(answers[4].gate_state, "conflicting")

    def test_answer_has_supporting_citation(self):
        case = self.cases[0]
        answer = RAGPipeline(self.documents, get_system("hybrid_gate")).answer(case)
        self.assertTrue(set(answer.citations) & set(case.gold_document_ids))

    def test_aggregate_metrics_are_bounded(self):
        pipeline = RAGPipeline(self.documents, get_system("hybrid_gate"))
        rows = [score_answer(case, pipeline.answer(case)) for case in self.cases]
        metrics = aggregate(rows)
        for key, value in metrics.items():
            if key != "cases":
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)

    def test_each_ablation_exercises_its_removed_signal(self):
        answerable_with_low_authority = self.cases[1]
        stale = self.cases[2]
        missing = self.cases[3]
        conflict = self.cases[4]
        checks = [
            ("gate_no_authority", answerable_with_low_authority, "conflicting"),
            ("gate_no_version", stale, "answerable"),
            ("gate_no_sufficiency", missing, "answerable"),
            ("gate_no_conflict", conflict, "answerable"),
        ]
        for system, case, expected in checks:
            with self.subTest(system=system):
                answer = RAGPipeline(self.documents, get_system(system)).answer(case)
                self.assertEqual(answer.gate_state, expected)


if __name__ == "__main__":
    unittest.main()

