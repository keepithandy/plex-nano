"""Offline invariants for the frozen candidate and separate review cases."""
from collections import Counter
import re
import unittest

from plex_p7_prepare_002 import DATASET, REVIEW_SET, build, fingerprints, serialize
from plex_p7_suite import checked_bytes, decode


class CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.review, cls.counts = build()

    def test_rebuild_and_freeze(self):
        for path, expected, digest in (
            (DATASET, self.rows, "6d1a0e71b0ed8afd9860d2dc296ba11377ddb0dcf21456df3102a890c7d07310"),
            (REVIEW_SET, self.review, "347ed5a0faeb5fcac6fe2bb0c476a62143bd03e3492372fd91442f18294a1bda"),
        ):
            self.assertEqual(checked_bytes(path, digest), serialize(expected))

    def test_split_sizes_and_pair_isolation(self):
        for split, pairs in (("train", 40), ("dev", 5), ("review", 5)):
            expected = dict(gen=2*pairs, one=2*pairs, two=pairs, fix=pairs, edit=pairs)
            self.assertEqual({k: n for (s, k), n in self.counts.items() if s == split}, expected)
        families = Counter(r["family"] for r in self.rows)
        self.assertEqual(len(families), 45)
        self.assertEqual(set(families.values()), {7})
        self.assertEqual(len({r["id"] for r in self.rows + self.review}), 350)
        self.assertTrue(all("split" not in r and "answer" not in r for r in self.review))

    def test_requested_files_only(self):
        shapes = set()
        for row in self.rows + self.review:
            kind = row["id"].split("-")[-1]
            if kind not in ("one", "two"):
                continue
            request, context = row["prompt"].split("\n\n", 1)
            requested = re.findall(r"^(\w+\.py): ", request, re.M)
            files = (decode(context) if context.startswith("{") else
                     dict(re.findall(r"^(\w+\.py):\n(.*?\n)(?=\n|\Z)", context, re.M | re.S)))
            answer = decode(row["answer"]) if "answer" in row else row["expected"]
            self.assertEqual(len(answer), 1 if kind == "one" else 2)
            self.assertEqual(set(requested), set(answer))
            self.assertTrue(2 <= len(files) <= 4)
            for path, source in answer.items():
                self.assertNotEqual(files[path], source)
                self.assertEqual(source.splitlines()[0], files[path].splitlines()[0])
                shapes.add((kind, "_batch(" in source))
        self.assertEqual(len(shapes), 4)

    def test_expression_renaming_preserves_operand_roles(self):
        def keys(expr):
            return list(fingerprints(expr))
        self.assertEqual(keys("def f(a,b): return a-b"), keys("def g(x,y): return x-y"))
        self.assertNotEqual(keys("def f(a,b): return a-b"), keys("def g(x,y): return y-x"))
