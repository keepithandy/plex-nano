"""Synthetic report checks. No GPU, sandbox or weights required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from plex_p7_report import (CANDIDATES, CONFIG_SHA, DATA, MODEL, PILOT_SHA, REVISION,
                             TRAINING_SHA, WEIGHTS, main, score_report, verify)
from plex_p7_review import render


def records():
    cases = json.loads(DATA.read_bytes())
    adapters = [dict(step=step, sha256=digest, revision=REVISION) for step, digest in WEIGHTS.items()]
    yield dict(type="metadata", dataset_sha256=PILOT_SHA, revision="1"*40,
               case_ids=[c["id"] for c in cases], checkpoints=adapters, model=MODEL,
               base_revision=REVISION, context_limit=4096, output_limit=1024,
               decoding="greedy", training_sha256=TRAINING_SHA, adapter_config_sha256=CONFIG_SHA)
    for label, adapter in zip(CANDIDATES, [None, *adapters]):
        yield dict(type="candidate", candidate=label, adapter=adapter, diagnostics={"adapter": adapter})
        for c in cases:
            result = dict(model=MODEL, revision=REVISION, adapter=adapter, text="pass",
                          input_tokens=37, generated_tokens=10, elapsed_seconds=0.5,
                          first_token_seconds=0.1, peak_reserved_bytes=1024, stop="eos")
            yield dict(type="response", candidate=label, id=c["id"], category=c["category"],
                       result=result, score="pass", functional="pass")
        yield dict(type="candidate_summary", candidate=label, total=len(cases), incomplete=0)
    yield dict(type="complete", responses=len(cases) * len(CANDIDATES), candidates=len(CANDIDATES))


def raw(rows):
    return b"".join(json.dumps(row).encode() + b"\n" for row in rows)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.rows = [json.loads(json.dumps(row)) for row in records()]

    def test_missing_extra_repeated_and_reordered(self):
        rows = self.rows
        for malformed in (rows[:-1], rows + [rows[-1]], rows[:3] + rows[4:],
                          rows[:2] + [rows[3], rows[2]] + rows[4:], rows[:3] + rows[2:]):
            with self.assertRaises(ValueError):
                verify(raw(malformed))

    @patch("plex_p7_report.behavior")
    def test_reject_before_judge(self, judge):
        for field, value in (("model", "different"), ("dataset_sha256", "x"),
                             ("adapter_config_sha256", "x"), ("decoding", "sample"),
                             ("case_ids", []), ("checkpoints", [])):
            rows = [dict(self.rows[0], **{field: value}), *self.rows[1:]]
            with self.assertRaises(ValueError):
                score_report(raw(rows), "test")
        self.rows[0]["checkpoints"][0]["sha256"] = WEIGHTS[30]
        with self.assertRaisesRegex(ValueError, "adapter"):
            score_report(raw(self.rows), "test")
        judge.assert_not_called()

    def test_unpinned_historical_pilot_only(self):
        self.rows[0].pop("training_sha256")
        with self.assertRaises(ValueError):
            verify(raw(self.rows))
        self.rows[0].pop("adapter_config_sha256")
        self.assertEqual(len(verify(raw(self.rows))[2]), 6)

    def test_alternate_instructions_cannot_be_mixed_with_standard_run(self):
        for profile in ("file-map-v1", "unknown", "standard"):
            self.rows[0].update(profile=profile, file_map_instruction="unverified prompt")
            with self.assertRaisesRegex(ValueError, "probe|profile"):
                verify(raw(self.rows))

    def test_per_response_checks(self):
        for field, value in (("input_tokens", 19), ("adapter", None), ("revision", "different"),
                             ("generated_tokens", 1025), ("elapsed_seconds", float("nan")),
                             ("first_token_seconds", -1)):
            with self.subTest(field=field):
                original = self.rows[12]["result"]
                self.rows[12]["result"] = dict(original, **{field: value})
                with self.assertRaises(ValueError):
                    verify(raw(self.rows))
                self.rows[12]["result"] = original

    @patch("plex_p7_report.behavior", return_value="pass")
    @patch("plex_p7_functional.run_function")
    def test_ignore_self_reported_scores_and_use_separate_denominators(self, run, probe):
        run.return_value = {"status": "EXIT_OK", "stdout": '{"status":"unsupported"}', "stderr": ""}
        with patch("builtins.print"):
            report = score_report(raw(self.rows), "test")
        base = report["candidates"]["base"]
        self.assertEqual(base["functional"], {"passed": 0, "total": 4})
        self.assertEqual(base["exact"], {"passed": 0, "total": 4})
        self.assertEqual(base["format"]["total"], 8)
        self.assertEqual(base["outcomes"], {"unsupported": 4})
        self.assertEqual(base["tokens_per_second"], 20)
        self.assertEqual(run.call_count, 24)

    def test_never_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "existing"
            path.write_text("preserve")
            with patch("sys.argv", ["report", "--input", str(path), "--output", str(path)]), \
                    patch("sys.stderr"), self.assertRaises(SystemExit):
                main()
            self.assertEqual(path.read_text(), "preserve")

    @patch("plex_p7_report.behavior", return_value="pass")
    @patch("plex_p7_report.assess")
    def test_private_html_escapes_answers_and_binds_raw_report(self, assess, _):
        self.rows[2]["result"]["text"] = "</pre><script>not_source()</script>"
        assess.return_value = dict(functional="unsupported", format=False,
                                   exact=None, structural=None)
        original = raw(self.rows)
        with patch("builtins.print"):
            scores = score_report(original, "test")
        review = render(original, scores)
        self.assertEqual(review.count("<details "), 8)
        self.assertEqual(review.count("<article>"), 48)
        self.assertIn("&lt;script&gt;", review)
        self.assertNotIn("<script>", review)
        self.assertNotIn('id="filter"', review)
        self.assertIn("default-src 'none'", review)
        self.rows[2]["result"]["text"] = "different"
        with self.assertRaisesRegex(ValueError, "Different raw report"):
            render(raw(self.rows), scores)
