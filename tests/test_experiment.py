"""Meaningful contract tests; no network, downloaded model, or GPU required."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_experiment import (BM25, METHODS, context_for, load_predictions, make_prompt,
                            normalize_answer, score_answer, summarize, validate_prediction_prefix,
                            canonical_json, digest_bytes, digest_file, verify_results, write_json, PROMPT_VERSION)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.documents = [
            {"id": "a", "title": "Aster returns", "text": "Aster returns have a 17 day window."},
            {"id": "b", "title": "Birch returns", "text": "Birch returns have a 23 day window."},
            {"id": "c", "title": "Cedar freight", "text": "Cedar freight costs 8 credits."},
            {"id": "d", "title": "Dogwood returns", "text": "Dogwood returns have a 31 day window."},
        ]
        self.known = {"id": "known", "split": "test", "category": "return_window", "question": "Aster return window?",
                      "answerable": True, "answers": ["17 days", "17 calendar days"], "gold_doc_ids": ["a"]}
        self.unknown = {"id": "unknown", "split": "test", "category": "missing_fact", "question": "Aster warranty length?",
                        "answerable": False, "answers": [], "gold_doc_ids": []}

    def test_scoring_preserves_units_negation_and_decimal(self):
        self.assertTrue(score_answer(" 17 DAYS. ", self.known)["correct"])
        self.assertFalse(score_answer("17", self.known)["correct"])
        self.assertFalse(score_answer("not 17 days", self.known)["correct"])
        self.assertNotEqual(normalize_answer("1.7 days"), normalize_answer("17 days"))

    def test_abstention_contract_and_invalid_denominator(self):
        self.assertTrue(score_answer("UNKNOWN!", self.unknown)["correct"])
        self.assertFalse(score_answer("I do not know", self.unknown)["abstained"])
        self.assertTrue(score_answer("I do not know", self.unknown)["non_sentinel_nonempty_on_unanswerable"])
        self.assertTrue(score_answer("...", self.unknown)["invalid"])
        self.assertFalse(score_answer("", self.unknown)["correct"])
        self.assertFalse(score_answer("", self.unknown)["non_sentinel_nonempty_on_unanswerable"])

    def test_bm25_fixed_ties_and_relevance(self):
        bm25 = BM25(list(reversed(self.documents)))
        self.assertEqual([r["id"] for r in bm25.search("unseenword", 3)], ["a", "b", "c"])
        self.assertEqual(bm25.search("Aster", 1)[0]["id"], "a")

    def test_oracle_has_no_unanswerable_clue_and_preserves_hits(self):
        bm25 = BM25(self.documents)
        for case in (self.known, self.unknown):
            self.assertEqual(context_for(case, "retrieved_context", bm25, 3),
                             context_for(case, "oracle_context", bm25, 3))
        missed = copy.deepcopy(self.known)
        missed["question"] = "Cedar freight Birch Dogwood"
        self.assertNotIn("a", context_for(missed, "retrieved_context", bm25, 3)[0])
        inserted = context_for(missed, "oracle_context", bm25, 3)[0]
        self.assertEqual(inserted[-1], "a")
        self.assertEqual(len(set(inserted)), 3)

    def test_prompt_contains_no_answerability_label(self):
        prompt = make_prompt(self.known["question"], [], {d["id"]: d for d in self.documents})
        self.assertIn("No policy passages supplied", prompt)
        self.assertNotIn("17 days", prompt)
        self.assertNotIn("answerable", prompt)

    def test_resume_requires_order_and_fingerprint(self):
        inputs = {"job_order": [["known", "no_context"], ["unknown", "no_context"]], "fingerprint": "fixed"}
        row = {"case_id": "known", "method": "no_context", "fingerprint": "fixed"}
        validate_prediction_prefix([row], inputs)
        with self.assertRaises(ValueError):
            validate_prediction_prefix([row, row], inputs)
        with self.assertRaises(ValueError):
            validate_prediction_prefix([{**row, "fingerprint": "changed"}], inputs)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "predictions.jsonl"
            path.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                load_predictions(path)
            path.write_text(json.dumps(row) + "\n")
            self.assertEqual(load_predictions(path), [row])

    def test_metrics_keep_different_denominators(self):
        rows = []
        for case in (self.known, self.unknown):
            for method in METHODS:
                rows.append({"case_id": case["id"], "split": "test", "method": method,
                             "raw_output": "17 days" if method != "no_context" else "UNKNOWN",
                             "context_ids": ["a"] if method != "no_context" else [],
                             "query_seconds": .1, "generated_tokens": 3, "hit_output_limit": False})
        result = summarize(rows, [self.known, self.unknown], {"seed": 2026, "bootstrap_resamples": 20})
        no_context, retrieved = result["groups"][:2]
        self.assertEqual(no_context["overall_correct_rate"], .5)
        self.assertEqual(retrieved["overall_correct_rate"], .5)
        self.assertEqual(retrieved["answerable_exact_accuracy"], 1)
        self.assertEqual(retrieved["unanswerable_non_sentinel_nonempty_rate"], 1)
        self.assertEqual(retrieved["always_abstain_reference"], .5)
        self.assertEqual(retrieved["answerable_context_hit_rate"], 1)
        self.assertEqual(result["paired_comparisons"][0]["improved"], 1)
        self.assertEqual(result["paired_comparisons"][0]["worsened"], 1)


    def test_verifier_detects_byte_tampering_and_rescores_saved_output(self):
        config = {"seed": 2026, "top_k": 3, "max_input_tokens": 512,
                  "max_new_tokens": 32, "bootstrap_resamples": 20}
        cases = [self.known, self.unknown]
        payload = {"config": config, "documents": self.documents, "cases": cases,
                   "source_sha256": {}, "data_sha256": {}, "methods": list(METHODS),
                   "prompt_version": PROMPT_VERSION, "mode": "test_fixture",
                   "job_order": [[c["id"], m] for c in cases for m in METHODS]}
        inputs = {**payload, "fingerprint": digest_bytes(canonical_json(payload).encode())}
        bm25 = BM25(self.documents)
        lookup = {d["id"]: d for d in self.documents}
        rows = []
        for case in cases:
            for method in METHODS:
                ids, ranked = context_for(case, method, bm25, 3)
                answer = "17 days" if case["answerable"] and ids else "UNKNOWN"
                rows.append({"case_id": case["id"], "method": method, "split": "test",
                             "category": case["category"], "fingerprint": inputs["fingerprint"],
                             "context_ids": ids, "retrieved": ranked,
                             "prompt": make_prompt(case["question"], ids, lookup),
                             "raw_output": answer, "scores": score_answer(answer, case),
                             "input_tokens": 10, "generated_tokens": 1,
                             "generated_token_ids": [1], "hit_output_limit": False,
                             "retrieval_seconds": .1, "prompt_seconds": .1,
                             "tokenize_seconds": .1, "generate_seconds": .1, "query_seconds": .4})
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_json(output / "inputs.json", inputs)
            write_json(output / "environment.json", {"execution_environment": {}, "sessions": []})
            write_json(output / "run_status.json", {"status": "complete", "completed_predictions": 6, "expected_predictions": 6, "fingerprint": inputs["fingerprint"]})
            write_json(output / "metrics.json", summarize(rows, cases, config))
            prediction_path = output / "predictions.jsonl"
            prediction_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            names = ["inputs.json", "environment.json", "run_status.json", "metrics.json", "predictions.jsonl"]
            write_json(output / "manifest_sha256.json", {n: digest_file(output / n) for n in names})
            self.assertEqual(verify_results(output)["predictions"], 6)
            rows[0]["raw_output"] = "19 days"
            prediction_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "Manifest hash mismatch"):
                verify_results(output)
            write_json(output / "manifest_sha256.json", {n: digest_file(output / n) for n in names})
            with self.assertRaisesRegex(ValueError, "Saved scoring mismatch"):
                verify_results(output)


if __name__ == "__main__":
    unittest.main()
