import unittest
from unittest.mock import patch
from plex_p7_compare import compare, MODEL, REVISION, ResidentComparison
from plex_p7_benchmark import FILE_MAP_INSTRUCTION

class Fake:
    def __init__(self):
        self.engine = self
        self.adapter = None
        self.calls = []
    def select(self, path, step):
        self.adapter = {"step": step}
    def diagnostics(self):
        return {}
    def generate(self, messages, max_new_tokens):
        self.calls.append((messages, max_new_tokens))
        return {"model": MODEL, "revision": REVISION, "adapter": self.adapter,
                "stop": "eos", "text": '{"a":"x = 1"}'}

class ComparisonTests(unittest.TestCase):
    def test_file_map_probe_changes_only_the_system_instruction(self):
        case = {"id": "a", "category": "multifile", "entry": "json",
                "prompt": "change these files", "expected": {"a": "answer_key = 1"}}
        standard, probe = Fake(), Fake()
        compare(standard, [case], [], lambda _: None, {})
        compare(probe, [case], [(10, "path")], lambda _: None, {10: {"step": 10}},
                file_map_probe=True)
        original, limit = standard.calls[0]
        for messages, budget in probe.calls:
            self.assertEqual(limit, budget)
            self.assertEqual(messages[1:], original[1:])
            self.assertNotEqual(messages[0], original[0])
            self.assertEqual(messages[0]["content"], FILE_MAP_INSTRUCTION)
            self.assertNotIn("answer_key", str(messages))

    def test_candidates_and_identical_prompts(self):
        client = Fake()
        rows = []
        cases = [{"id":"a","category":"edit","entry":"json","prompt":"test",
                  "expected":{"a":"x = 1"}}]
        compare(client, cases, [(10,"a"),(30,"b")], rows.append,
                {10:{"step":10},30:{"step":30}})
        self.assertEqual(len(client.calls), 3)
        self.assertTrue(all(c == client.calls[0] for c in client.calls))
        self.assertEqual(rows[-1]["responses"], 3)
        self.assertEqual([r["json_valid"] for r in rows if r["type"]=="candidate_summary"], [1,1,1])

    def test_preflight_mismatch_fails(self):
        with self.assertRaisesRegex(RuntimeError, "preflight"):
            compare(Fake(), [], [(10,"a")], lambda r: None, {10:{"step":11}})

    def test_result_identity_mismatch_fails(self):
        client = Fake()
        cases = [{"id":"a","category":"edit","entry":"exact","prompt":"test","expected":"x=1"}]
        with patch.object(client, "generate", return_value={"model":"wrong","revision":REVISION,"adapter":None,"stop":"eos","text":"x=1"}):
            with self.assertRaisesRegex(RuntimeError, "Generation identity"):
                compare(client, cases, [], lambda r: None, {})

    def test_reject_nonbase_engine(self):
        client = Fake()
        client.model = object()
        client.adapter = {"step":10}
        with self.assertRaises(ValueError):
            ResidentComparison(client)

if __name__ == "__main__":
    unittest.main()
