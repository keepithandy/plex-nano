"""Experiment 002 contracts. No weights, optimizer loads or GPU calls."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import plex_p7_eval_002 as ev
import plex_p7_stage_002 as stage
from plex_p7_benchmark import run
from plex_p7_policy_002 import STANDARD, PROBE, decision, file_details
from plex_p7_suite import ROOT, decode


def grades(passed, size=10):
    return {i: dict(functional="pass" if i in passed else "wrong_answer@1", eos=True,
                    category="generation" if i < 5 else "multifile", file_set=True)
            for i in range(size)}


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.base = {STANDARD: grades({0, 1, 5}), PROBE: grades({0, 1, 5, 6})}

    def check(self, expected, result, loss=1.0):
        self.assertEqual(decision(self.base, [(1, loss, result)])["action"], expected)

    def test_both_controls_and_category_floors(self):
        self.check("review", grades({0, 1, 5, 6, 7}))
        self.check("stage", grades({0, 1, 2, 5, 6}))
        self.check("stage", grades({0, 1, 5, 7, 8}))
        self.check("stage", grades({0, 5, 6, 7, 8}))
        self.check("review", grades({0, 2, 5, 6, 7}))
        self.base[PROBE] = grades(range(10))
        self.assertEqual(decision(self.base, [])["action"], "retain-base")

    def test_reject_even_when_total_improves(self):
        self.check("reject", grades({0, 1, 6, 7, 8, 9}))
        self.check("reject", grades({2, 3, 4, 5, 6, 7}))
        for field in ("eos", "file_set"):
            result = grades({0, 1, 5, 6, 7})
            result[9][field] = False
            self.check("reject", result)
        with self.assertRaises(ValueError):
            decision(self.base, [(1, 1, grades(set())), (2, 1, self.base[STANDARD])])

    def test_patience_boundaries_and_cap(self):
        def trial(*losses):
            return decision(self.base, [(i, loss, self.base[STANDARD])
                                        for i, loss in zip(stage.STEPS, losses)])
        self.assertEqual(trial(1, 1.10)["action"], "stage")
        self.assertEqual(trial(1, 1.101)["action"], "reject")
        self.assertEqual(trial(1, 1, .99)["stale"], 0)
        self.assertEqual(trial(1, 1, .991)["reason"], "patience exhausted")
        self.assertEqual(trial(1, .9, .8, .7, .6, .5)["reason"], "step cap")
        for invalid in (float("nan"), -1, True):
            with self.assertRaises(ValueError):
                trial(invalid)
        with self.assertRaises(ValueError):
            decision(self.base, [(2, 1, self.base[STANDARD])])

    def test_review_requires_gain_and_no_loss_against_either(self):
        for passed, action in [({0, 1, 5, 6}, "retain-base"), ({0, 1, 5, 7, 8}, "retain-base"),
                               ({0, 1, 5, 6, 7}, "manual-inspection")]:
            self.assertEqual(decision(self.base, [], grades(passed))["action"], action)

    def test_filenames(self):
        case = dict(expected={"a": "", "b": ""}, checks={"a": {"name": "f"}, "b": {"name": "g"}})
        def parse(text):
            return file_details(case, {"text": text})
        self.assertTrue(parse('{"a":"", "a":"", "b":""}')["invalid_map"])
        self.assertTrue(parse('{"a":1}')["invalid_map"])
        self.assertTrue(parse(chr(96)*3 + 'json\n{"a":"","b":""}\n' + chr(96)*3)["file_set"])
        errors = parse('{"c":"def f(): pass", "b":""}')
        self.assertEqual((errors["missing"], errors["extra"], errors["misplaced"]), (["a"], ["c"], [["f", "c"]]))


def fake_adapter(path):
    return path / "adapter", dict(step=int(path.name[-4:]), checkpoint=str(path),
                                 sha256=stage.digest(path / stage.WEIGHTS), revision=ev.REVISION)


def make_stage(root, step, parent=None):
    path = root / f"run{step}" / f"checkpoint-{step:04d}"
    (path / "adapter").mkdir(parents=True)
    (path.parent / "adapter").mkdir()
    metrics = [dict(step=i, loss=.5, gradient_norm=.25, validation_loss=[1/i]*35)
               for i in range(1, step+1)]
    state = dict(step=step, identity=stage.IDENTITY, parameters=["lora_A"], metrics=metrics)
    config = dict(lora_alpha=32, lora_dropout=.05, bias="none",
                  target_modules=[x+"_proj" for x in "q k v o gate up down".split()])
    if step == 2:
        config["target_modules"].reverse()
    for folder in (path, path.parent):
        (folder / stage.CONFIG).write_bytes(ev.encoded(config))
        (folder / stage.WEIGHTS).write_bytes(str(step).encode())
    (path / "state.json").write_bytes(ev.encoded(state))
    (path / "optimizer.pt").write_bytes(b"never deserialize")
    receipt = dict(trainer=stage.trainer_hash(), checkpoint=stage.snapshot(path),
                   parent=stage.snapshot(parent) if parent else None)
    report = dict(**stage.IDENTITY, train_tokens=48449, metrics=metrics,
                  validation_loss=metrics[-1]["validation_loss"], reload_loss=1/step,
                  experiment_002=receipt)
    (path.parent / "report.json").write_bytes(ev.encoded(report))
    return path


class FakeEngine:
    adapter = None

    def diagnostics(self):
        return dict(gpu="fake", total_bytes=1, quantization="NF4 double quant / BF16",
                    context_limit=4096, output_limit=1024, adapter=self.adapter)


class FakeClient:
    def __init__(self, engine):
        self.engine = engine
        self.cases = {}
        for name in ("development-001", "review-002"):
            cases = decode((ROOT / f"benchmarks/p7/{name}.json").read_bytes())
            for i, case in enumerate(cases):
                self.cases[case["prompt"]] = i, case

    def select(self, path, step):
        self.engine.adapter = fake_adapter(path)[1]

    def generate(self, messages, max_new_tokens):
        i, case = self.cases[messages[1]["content"]]
        target = case.get("reference", case["expected"])
        text = json.dumps(target) if isinstance(target, dict) else target
        if (self.engine.adapter or {}).get("step", 0) < 2 and i in (2, 3, 80, 81):
            text = "{}"
        return dict(model=ev.MODEL, revision=ev.REVISION, adapter=self.engine.adapter,
                    text=text, input_tokens=100, generated_tokens=30, stop="eos",
                    elapsed_seconds=1, first_token_seconds=.1, peak_reserved_bytes=100)


class SessionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run_dir = self.root / "session"
        self.first = make_stage(self.root, 1)
        self.second = make_stage(self.root, 2, self.first)
        for mock in (patch.object(stage, "validate_adapter", fake_adapter),
                     patch.object(ev, "Engine", FakeEngine),
                     patch.object(ev, "ResidentComparison", FakeClient),
                     patch.object(ev, "version", return_value="test"),
                     patch.object(ev, "behavior", return_value="pass"),
                     patch("plex_p7_functional.behavior", return_value="pass")):
            mock.start()
            self.addCleanup(mock.stop)

    def evaluate(self, action="verify", checkpoint=None):
        return ev.execute(self.run_dir, action, checkpoint)

    def test_complete_session_and_review_lock(self):
        self.assertEqual(self.evaluate("base")["next_step"], 1)
        with self.assertRaises(ValueError):
            self.evaluate("stage", self.second)
        with self.assertRaises(ValueError):
            self.evaluate("review")
        self.assertEqual(self.evaluate("stage", self.first)["next_step"], 2)
        lock = self.evaluate("stage", self.second)
        self.assertEqual(lock["locked_step"], 2)
        self.assertEqual(self.evaluate(), lock)
        with self.assertRaises(ValueError):
            self.evaluate("stage", self.second)
        self.assertEqual(self.evaluate("review")["action"], "manual-inspection")
        self.assertEqual(self.evaluate()["action"], "manual-inspection")
        with self.assertRaises(ValueError):
            self.evaluate("review")
        self.assertEqual(len(list(self.run_dir.glob("*.scores.json"))), 4)

    def test_evidence_rejected_before_next_collection(self):
        self.evaluate("base")
        self.evaluate("stage", self.first)
        path = self.second.parent / "report.json"
        original = decode(path.read_bytes())
        for field, value in (("dataset_sha256", "other"), ("reload_loss", 2),
                             ("validation_loss", []), ("experiment_002", {})):
            path.write_bytes(ev.encoded(dict(original, **{field: value})))
            with self.assertRaises((KeyError, ValueError)):
                self.evaluate("stage", self.second)
        changed = copy.deepcopy(original)
        changed["experiment_002"]["parent"]["optimizer.pt"] = "wrong"
        path.write_bytes(ev.encoded(changed))
        with self.assertRaises(ValueError):
            self.evaluate("stage", self.second)
        path.write_bytes(ev.encoded(original))
        for name in ("optimizer.pt", "state.json", stage.CONFIG, stage.WEIGHTS):
            component = self.first / name
            raw = component.read_bytes()
            component.write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                self.evaluate()
            component.write_bytes(raw)
        self.assertFalse((self.run_dir / "step-0002.jsonl").exists())

    def test_incomplete_duplicate_prompt_and_identity_drift(self):
        self.evaluate("base")
        path = self.run_dir / "base.jsonl"
        lines = path.read_bytes().splitlines(keepends=True)
        for changed in (lines[:-1], lines[:3]+lines[2:], lines+[lines[-1]]):
            path.write_bytes(b"".join(changed))
            with self.assertRaises(ValueError):
                self.evaluate()
        for key, value in (("adapter", {}), ("revision", "other"), ("input_tokens", -1),
                           ("first_token_seconds", 3), ("stop", "missing"), ("text", "changed")):
            row = decode(lines[2])
            row["result"][key] = value
            path.write_bytes(b"".join(lines[:2]+[ev.encoded(row)]+lines[3:]))
            with self.assertRaises(ValueError):
                self.evaluate()
        row = decode(lines[2])
        row["request"]["messages"][0]["content"] = "drift"
        path.write_bytes(b"".join(lines[:2]+[ev.encoded(row)]+lines[3:]))
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_prompt_parity(self):
        cases = decode(ev.DEVELOPMENT.read_bytes())
        observed = []
        client = FakeClient(FakeEngine())
        generate = client.generate
        def capture(messages, max_new_tokens):
            observed.append(messages)
            return generate(messages, max_new_tokens)
        client.generate = capture
        list(run(client, cases))
        list(run(client, [c for c in cases if c["entry"] == "json"], file_map_probe=True))
        self.assertEqual(observed, [r["messages"] for r in ev.requests(cases)])

    def test_recovery_and_fail_closed(self):
        with patch.object(ev, "behavior", return_value="unsupported"):
            with self.assertRaises(RuntimeError):
                self.evaluate("base")
        self.assertFalse(self.run_dir.exists())
        with patch.object(ev, "grade_arm", side_effect=RuntimeError("judge failed")):
            with self.assertRaises(RuntimeError):
                self.evaluate("base")
        with patch.object(ev, "collect", side_effect=AssertionError("unexpected collection")):
            with self.assertRaises(ValueError):
                self.evaluate("stage", self.first)
            self.assertEqual(self.evaluate()["next_step"], 1)
            with patch.object(ev, "version", return_value="changed"):
                with self.assertRaises(ValueError):
                    self.evaluate()
            path = self.run_dir / "base.scores.json"
            path.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                self.evaluate("stage", self.first)

    def test_reject_configuration_and_history_drift_even_with_updated_receipt(self):
        first = stage.inspect_stage(self.first, 1, None)
        path = self.second.parent / "report.json"
        state_path = self.second / "state.json"
        report = decode(path.read_bytes())
        state = decode(state_path.read_bytes())
        for field, value in (("gradient_norm", 0), ("validation_loss", [0]*34), ("loss", 12)):
            edited = copy.deepcopy(state)
            edited["metrics"][0][field] = value
            report["metrics"] = edited["metrics"]
            state_path.write_bytes(ev.encoded(edited))
            report["experiment_002"]["checkpoint"] = stage.snapshot(self.second)
            path.write_bytes(ev.encoded(report))
            with self.assertRaises(ValueError):
                stage.inspect_stage(self.second, 2, first)
        state_path.write_bytes(ev.encoded(state))
        report["metrics"] = state["metrics"]
        config = decode((self.second / stage.CONFIG).read_bytes())
        config["lora_alpha"] = 16
        for folder in (self.second, self.second.parent):
            (folder / stage.CONFIG).write_bytes(ev.encoded(config))
        report["experiment_002"]["checkpoint"] = stage.snapshot(self.second)
        path.write_bytes(ev.encoded(report))
        with self.assertRaisesRegex(ValueError, "configuration"):
            stage.inspect_stage(self.second, 2, first)
