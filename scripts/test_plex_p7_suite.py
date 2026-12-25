"""No GPU or execution of candidate code required."""
import ast
from collections import Counter
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from plex_p7_benchmark import DATA
from plex_p7_compare import STEPS
from plex_p7_suite import (DEVELOPMENT, DEVELOPMENT_SHA, PILOT_SHA, ROOT, TRAINING_SHA,
                           WEIGHTS, check_checkpoint, checked_bytes, decode)


class SuiteTests(unittest.TestCase):
    def setUp(self):
        self.cases = decode(checked_bytes(DEVELOPMENT, DEVELOPMENT_SHA))

    def test_frozen_inputs_and_no_exact_overlap(self):
        pilot = decode(checked_bytes(DATA, PILOT_SHA))
        training = decode(checked_bytes(ROOT / "training/p7/expanded-001.json", TRAINING_SHA))
        seed = decode((ROOT / "training/p7/seed.json").read_bytes())
        self.assertEqual(tuple(WEIGHTS), STEPS)
        self.assertEqual(Counter(c["category"] for c in self.cases),
                         dict(generation=25, bugfix=30, edit=25, multifile=20))
        def prompts(rows):
            return {" ".join(r["prompt"].split()).casefold() for r in rows}
        self.assertEqual(len(prompts(self.cases)), 100)
        self.assertEqual(len({c["id"] for c in self.cases}), 100)
        self.assertFalse(prompts(self.cases) & prompts(pilot + training + seed))
        answers = {r["answer"].strip() for r in training + seed}
        for case in self.cases:
            for source, _, _ in self.functions(case):
                self.assertNotIn(source.strip(), answers)

    @staticmethod
    def functions(case):
        if case["entry"] == "json":
            for name, source in case["expected"].items():
                check = case["checks"][name]
                yield source, check["name"], check["vectors"]
        elif case["entry"] == "exact":
            yield case["expected"], case["checks"]["name"], case["checks"]["vectors"]
        else:
            yield case["reference"], case["entry"], case["expected"]

    def test_every_function_has_distinct_calls_and_matching_signature(self):
        for case in self.cases:
            with self.subTest(case=case["id"]):
                if case["entry"] == "json":
                    self.assertEqual(case["expected"].keys(), case["checks"].keys())
                for source, name, vectors in self.functions(case):
                    (function,) = ast.parse(source).body
                    self.assertIsInstance(function, ast.FunctionDef)
                    self.assertEqual(function.name, name)
                    self.assertGreaterEqual(len(vectors), 2)
                    self.assertEqual(len({repr(args) for args, _ in vectors}), len(vectors))
                    for args, _ in vectors:
                        self.assertEqual(len(args), len(function.args.args))

    def test_strict_inputs(self):
        for raw in ('{"x": 1, "x": 2}', '[NaN]', '[Infinity]'):
            with self.assertRaises(ValueError):
                decode(raw)
        with self.assertRaises(ValueError):
            checked_bytes(DATA, DEVELOPMENT_SHA)

    def test_pinned_checkpoint_rejects_substitutions(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "adapter"
            adapter.mkdir()
            with self.assertRaisesRegex(ValueError, "adapter digest"):
                check_checkpoint(adapter, {"step": 10, "sha256": WEIGHTS[30]})
            identity = {"step": 10, "sha256": WEIGHTS[10]}
            (adapter / "adapter_config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                check_checkpoint(adapter, identity)
            (adapter.parent / "state.json").write_text('{"identity":{"dataset_sha256":"x"}}')
            with patch("plex_p7_suite.checked_bytes"), self.assertRaisesRegex(ValueError, "training data"):
                check_checkpoint(adapter, identity)
