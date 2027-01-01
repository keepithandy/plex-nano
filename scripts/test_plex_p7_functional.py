"""Verify typed assertions and separation of fidelity, format and execution."""
import json
import unittest
from unittest.mock import patch

from plex_p7_functional import InfrastructureError, assess, behavior, check_reference, same_value
from plex_p7_suite import DEVELOPMENT, DEVELOPMENT_SHA, checked_bytes, decode


class ProtocolTests(unittest.TestCase):
    def test_typed_nested_values(self):
        self.assertFalse(same_value(True, 1))
        self.assertFalse(same_value({"a": [1.0]}, {"a": [1]}))
        self.assertTrue(same_value([{"a": None}], [{"a": None}]))
        self.assertFalse(same_value([1, 2], [1]))

    @patch("plex_p7_functional.run_function")
    def test_protocol_cannot_claim_pass(self, launch):
        for reply in ['{"status":"pass"}', '[]', 'garbage', '{"status":"returned","values":[]}',
                      '{"status":"returned","values":[1],"values":[2]}']:
            launch.return_value = {"status": "EXIT_OK", "stderr": "", "stdout": reply}
            with self.assertRaises(InfrastructureError):
                behavior("anything", "f", [([1], 2)])
        for status in ("SANDBOX_UNAVAILABLE", "EXECUTION_ERROR"):
            launch.return_value = {"status": status}
            with self.assertRaises(InfrastructureError):
                behavior("anything", "f", [([1], 2)])

    @patch("plex_p7_functional.run_function")
    def test_answers_remain_outside_and_timeout_is_distinct(self, launch):
        launch.return_value = {"status": "TIMEOUT"}
        self.assertEqual(behavior("source", "f", [([1], 2)]), "timeout")
        launch.assert_called_once_with("source", "f", [[1]])

    @patch("plex_p7_functional.run_function")
    def test_truncated_or_invalid_file_maps_never_launch(self, launch):
        case = {"entry": "json", "expected": {"a.py": "x=1"}, "checks": {"a.py": {}}}
        for text, status in [('{"a.py":"x","a.py":"y"}', "invalid_json"),
                             ('{"a.py":null}', "invalid_json"),
                             ('{"b.py":"x=1"}', "wrong_files")]:
            grade = assess(case, {"stop": "eos", "text": text})
            self.assertEqual(grade["functional"], status)
            self.assertFalse(grade["exact"])
        self.assertEqual(assess(case, {"stop": "length"})["functional"], "incomplete")
        launch.assert_not_called()


class FunctionalRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = decode(checked_bytes(DEVELOPMENT, DEVELOPMENT_SHA))

    def test_all_100_references(self):
        for case in self.cases:
            with self.subTest(case=case["id"]):
                check_reference(case)

    def test_original_bugs_fail(self):
        for case in self.cases:
            if case["category"] == "bugfix":
                with self.subTest(case=case["id"]):
                    original = case["prompt"].split("\n", 1)[1]
                    outcome = assess(case, {"stop": "eos", "text": original})["functional"]
                    self.assertNotIn(outcome, ("pass", "unsupported", "syntax_error", "wrong_name"))

    def test_format_is_separate_from_correctness(self):
        case = next(c for c in self.cases if c["entry"] == "exact")
        fenced = "\x60\x60\x60python\n" + case["expected"] + "\x60\x60\x60"
        grade = assess(case, {"stop": "eos", "text": fenced})
        self.assertEqual(grade, dict(format=False, exact=False, structural=True, functional="pass"))
        self.assertEqual(behavior("def f(x): return 1", "f", [([1], True)]), "wrong_answer@1")

    def test_both_changed_files_must_work(self):
        case = next(c for c in self.cases if c["entry"] == "json")
        files = dict(case["expected"])
        files["errors.py"] = "def too_big(n): return False"
        grade = assess(case, {"stop": "eos", "text": json.dumps(files)})
        self.assertTrue(grade["format"])
        self.assertFalse(grade["structural"])
        self.assertEqual(grade["functional"], "wrong_answer@3")
        self.assertEqual(grade["file"], "errors.py")
