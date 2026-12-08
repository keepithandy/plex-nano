"""Synthetic numeric fixtures only; no weights, owner data or optimizer."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("contract", Path(__file__).with_name("plex_m12_training_contract.py"))
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)


class ContractSmoke(unittest.TestCase):
    def test_causal_alignment_first_answer_and_terminal_eos(self):
        packed = contract.packed_copy([11, 12, 13], [21, 22], 1191)
        self.assertEqual(packed["inputIds"], [11, 12, 13, 21, 22])
        self.assertEqual(packed["targetIds"], [-100, -100, 21, 22, 3])
        self.assertEqual(packed["supervisedPositions"], 3)
        self.assertEqual(len(packed["inputIds"]), len(packed["targetIds"]))

    def test_control_tokens_and_context_refused(self):
        for p, a in (([3], [20]), ([10], [3]), ([10], [1191]), ([True], [20]),
                     ([10], []), ([10], [20] * 96), ([10] * 1023, [20])):
            with self.subTest(p=len(p), a=len(a)), self.assertRaises(ValueError):
                contract.packed_copy(p, a, 1191)

    def test_exact_stage_budget_and_split_isolation(self):
        train = {f"fixture-train-{i}": 4 for i in range(256)}
        dev = [f"fixture-development-{i}" for i in range(64)]
        for stage, updates in (("M12-B", 8), ("M12-C", 50)):
            a = contract.review_schedule(stage, train, dev, 17, 500)
            b = contract.review_schedule(stage, dict(reversed(list(train.items()))), dev, 17, 500)
            self.assertEqual(a, b)
            self.assertEqual(len(a["schedule"]), updates)
            self.assertEqual(len({s["recordId"] for s in a["schedule"]}), updates)
            self.assertTrue(all(s["recordId"] in train for s in a["schedule"]))
            self.assertEqual(a["supervisedPositions"], updates * 4)
            self.assertFalse(a["trainingAuthorized"])
            self.assertEqual(a["optimizerUpdatesCompleted"], 0)
            self.assertFalse(a["workerImplemented"])
        with self.assertRaisesRegex(ValueError, "token budget"):
            contract.review_schedule("M12-B", train, dev, 17, 31)
        dev[0] = next(iter(train))
        with self.assertRaisesRegex(ValueError, "split isolation"):
            contract.review_schedule("M12-B", train, dev, 17, 500)
        with self.assertRaisesRegex(ValueError, "Unsupported stage"):
            contract.review_schedule("M13", train, dev, 17, 500)


if __name__ == "__main__":
    unittest.main()
