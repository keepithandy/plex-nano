"""Synthetic receipt fixtures only; never owner data or training."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

audit = load("plex_m12_evidence_audit")
probe = load("plex_m12_source_conditioning")


class EvidenceSmoke(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "fixture"
        self.rows = []
        for template in probe.TEMPLATES:
            for split, name, token in (("train", "score", 4), ("probe-only", "value", 5)):
                for digit in ("0", "1"):
                    scores = probe.score_target(
                        [[0., 5., 1.] if token == 4 else [0., 1., 5.], [5., 0., 0.]], [token, 3])
                    self.rows.append({"id": f"m11-{split}-{name}-{digit}", "template": template,
                        "split": split, "digit": digit, "promptTokens": 4, "answerTokens": 1,
                        "sourceContrastPosition": 0, "sourceContrastTokenIds": {"score": 4, "value": 5},
                        "valueMinusScoreLogit": -4. if token == 4 else 4., "scores": scores,
                        "checkpointSha256": probe.WEIGHTS_SHA})
        probe.save_report(self.folder, self.folder.parent, self.rows,
                          probe.summarize(self.rows), "a" * 64)

    def hashes(self):
        return [hashlib.sha256((self.folder / name).read_bytes()).hexdigest()
                for name in ("report.json", "rows.jsonl")]

    def test_valid_and_recomputed(self):
        result = audit.audit(self.folder, *self.hashes())
        self.assertEqual(result["summary"]["sourceContrasts"]["m11-trained"]["switchedPreferencePairs"], 2)
        self.assertFalse(result["trainingAuthorized"])
        self.assertFalse(result["gpuExecutionIndependentlyVerified"])

    def test_exact_digest_rejects_tampering(self):
        hashes = self.hashes()
        with (self.folder / "rows.jsonl").open("ab") as stream:
            stream.write(b" ")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            audit.audit(self.folder, *hashes)

    def test_changed_aggregate_rejected_even_if_rehashed(self):
        path = self.folder / "report.json"
        report = json.loads(path.read_text())
        report["summary"]["groups"]["m11-trained/train"]["firstTokenEosCases"] = 2
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "aggregate mismatch"):
            audit.audit(self.folder, *self.hashes())

    def test_bad_context_and_case_summary(self):
        self.rows[0]["scores"]["prematureEosSteps"] = 1
        with self.assertRaisesRegex(ValueError, "Case score mismatch"):
            audit.recompute(self.rows)
        self.rows[0]["scores"]["prematureEosSteps"] = 0
        self.rows[0]["digit"] = "1"
        with self.assertRaisesRegex(ValueError, "frozen context"):
            audit.recompute(self.rows)


if __name__ == "__main__":
    unittest.main()
