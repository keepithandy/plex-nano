"""CPU-only checkpoint metadata and launch argument regression tests."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from plex_p7_worker import MODEL, REVISION, validate_adapter
from plex_p7_client import Client, worker_command


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.adapter = self.root / "adapter"
        self.adapter.mkdir()
        self.state = {"identity": {"model": MODEL, "revision": REVISION,
                                   "rank": 16}, "step": 10}
        self.config = {"base_model_name_or_path": MODEL, "revision": None,
                       "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 16}
        self.weights = self.adapter / "adapter_model.safetensors"
        # Metadata-only fixture; PEFT tensor decoding requires a separate test.
        self.weights.write_bytes(b"fixture")
        self.write_metadata()

    def write_metadata(self):
        (self.root / "state.json").write_text(json.dumps(self.state))
        (self.adapter / "adapter_config.json").write_text(json.dumps(self.config))

    def test_identity(self):
        path, identity = validate_adapter(self.root)
        self.assertEqual(path, self.adapter.resolve())
        self.assertEqual(identity["step"], 10)
        self.assertEqual(identity["revision"], REVISION)
        self.assertEqual(identity["sha256"], hashlib.sha256(b"fixture").hexdigest())

    def test_wrong_revision(self):
        self.state["identity"]["revision"] = "wrong"
        self.write_metadata()
        with self.assertRaises(ValueError):
            validate_adapter(self.root)

    def test_wrong_model(self):
        self.config["base_model_name_or_path"] = "wrong"
        self.write_metadata()
        with self.assertRaises(ValueError):
            validate_adapter(self.root)

    def test_wrong_rank(self):
        self.config["r"] = 8
        self.write_metadata()
        with self.assertRaises(ValueError):
            validate_adapter(self.root)

    def test_invalid_step(self):
        self.state["step"] = True
        self.write_metadata()
        with self.assertRaises(ValueError):
            validate_adapter(self.root)

    def test_missing_weights(self):
        self.weights.unlink()
        with self.assertRaises(ValueError):
            validate_adapter(self.root)

    def test_empty_weights(self):
        self.weights.write_bytes(b"")
        with self.assertRaises(ValueError):
            validate_adapter(self.root)

    def test_pickle_rejected(self):
        (self.adapter / "adapter_model.bin").touch()
        with self.assertRaises(ValueError):
            validate_adapter(self.root)

    def test_missing_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            validate_adapter(self.root / "missing")

    def test_invalid_json(self):
        (self.root / "state.json").write_text("{")
        with self.assertRaises(ValueError):
            validate_adapter(self.root)

    def test_default_launch(self):
        self.assertNotIn("--adapter-checkpoint", worker_command())

    def test_explicit_launch(self):
        path = "/home/user/checkpoint with spaces"
        self.assertEqual(worker_command(path)[-2:], ["--adapter-checkpoint", path])

    def test_conflicting_launch(self):
        with self.assertRaises(ValueError):
            Client(command=["unused"], adapter_checkpoint=self.root)


if __name__ == "__main__":
    unittest.main()
