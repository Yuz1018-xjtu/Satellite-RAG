"""Offline tests: small examples and verification of historical results."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from retrieval import split_text, cosine_similarity, retrieve
from evaluation import evaluate_hit, evaluate_recall, evaluate_answer
from experiments import summarize_records, compare_generation

ROOT = Path(__file__).resolve().parents[1]


class FakeModel:
    def encode(self, question):
        return np.array([1.0, 0.0])


class CoreTests(unittest.TestCase):
    def test_split_text(self):
        self.assertEqual(split_text("ABCDEFGHIJKL", 5, 2), ["ABCDE", "DEFGH", "GHIJK", "JKL"])
        with self.assertRaises(ValueError):
            split_text("ABC", 3, 3)

    def test_cosine(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)

    def test_retrieve(self):
        result = retrieve("question", ["B", "A", "C"], [[0, 1], [1, 0], [-1, 0]], FakeModel(), 2)
        self.assertEqual([text for text, _ in result], ["A", "B"])

    def test_evidence_metrics(self):
        result = [("卫星通信时延", 0.9)]
        self.assertEqual(evaluate_hit(result, "时延"), 1)
        self.assertEqual(evaluate_hit(result, "频率"), 0)
        self.assertEqual(evaluate_recall(result, ["时延", "频率"]), 0.5)

    def test_keyword_metric(self):
        self.assertEqual(evaluate_answer("传播距离和频率", ["距离", "频率"]), 1)
        self.assertEqual(evaluate_answer("传播距离", ["距离", "频率"]), 0)
        # This intentionally preserves the known false-positive limitation.
        self.assertEqual(evaluate_answer("与频率无关", ["频率"]), 1)

    def test_comparison_mock(self):
        data = [{"id": "mock", "question": "问题", "reference_answer": "答案", "relevant_texts": ["证据"], "keywords": ["答案"]}]
        with patch("experiments.generate_answer", return_value="未知") as baseline, patch("experiments.rag_answer", return_value=("答案", [("证据", np.float32(0.9))])) as rag:
            b, r, records = compare_generation(data, [], [], None, 5)
        self.assertEqual((b, r, records[0]["recall"]), (0.0, 1.0, 1.0))
        self.assertEqual(baseline.call_count, 1)
        self.assertEqual(rag.call_count, 1)
        json.dumps(records)

    def test_saved_experiments(self):
        data = json.loads((ROOT / "data" / "eval_dataset.json").read_text(encoding="utf-8"))
        text = (ROOT / "data" / "knowledge.txt").read_text(encoding="utf-8")
        chunks = set(split_text(text, 80, 10))
        self.assertEqual(len(text), 3584)
        self.assertEqual([len(split_text(text, s, 10)) for s in [40, 80, 120]], [120, 52, 33])
        expected = {"dev": (20, .85, .825, .75, .90), "test": (10, .70, .70, .60, .80)}
        for split in ["dev", "test"]:
            records = json.loads((ROOT / "results" / f"{split}_comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(len(records), len(data[split]))
            for sample, record in zip(data[split], records):
                for key in ["id", "question", "reference_answer", "relevant_texts", "keywords"]:
                    self.assertEqual(record[key], sample[key])
                self.assertTrue(all(e in text for e in record["relevant_texts"]))
                self.assertTrue(all(c in chunks for c, _ in record["retrieved"]))
                self.assertEqual(evaluate_recall(record["retrieved"], record["relevant_texts"]), record["recall"])
                for prefix, key in [("baseline", "baseline_answer"), ("rag", "rag_answer")]:
                    self.assertEqual(evaluate_answer(record[key], record["keywords"]), record[f"{prefix}_correct"])
            metrics = summarize_records(records)
            for key, value in zip(["n", "hit", "recall", "baseline", "rag"], expected[split]):
                self.assertAlmostEqual(metrics[key], value)


if __name__ == "__main__":
    unittest.main()
