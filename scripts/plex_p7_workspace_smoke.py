"""CPU regression tests for review-first editing."""
import json
import tempfile
import unittest
from pathlib import Path
from plex_p7_workspace import Workspace, MAX_BYTES


class FakeClient:
    def __init__(self, text, stop="eos"):
        self.result = {"text": text, "stop": stop}

    def generate(self, messages, max_new_tokens):
        self.messages = messages
        return self.result


def proposal(source, stop="eos"):
    return FakeClient(json.dumps({"source": source}), stop)


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.ws = Workspace()
        self.ws.load("x = 1\n")

    def test_preview_accept_undo(self):
        diff = self.ws.propose(proposal("x = 2\n"), "change x")
        self.assertIn("-x = 1", diff)
        self.assertIn("+x = 2", diff)
        self.assertEqual(self.ws.source, "x = 1\n")
        self.ws.accept()
        self.assertTrue(self.ws.dirty)
        self.ws.undo()
        self.assertFalse(self.ws.dirty)

    def test_reject(self):
        self.ws.propose(proposal("x = 2"), "change")
        self.ws.reject()
        with self.assertRaises(ValueError):
            self.ws.accept()

    def test_stale(self):
        self.ws.propose(proposal("x = 2"), "change")
        self.ws.source = "x = 3"
        with self.assertRaises(ValueError):
            self.ws.accept()
        self.assertEqual(self.ws.source, "x = 3")

    def test_malformed_and_incomplete(self):
        for client in (FakeClient("not JSON"), FakeClient('{"source":"a","source":"b"}'),
                       FakeClient('{"source":42}'), FakeClient('{"source":"a","extra":1}'),
                       proposal("x", "length"), proposal("x", "cancelled"),
                       proposal("a\x00b"), proposal("a" * (MAX_BYTES + 1))):
            self.ws.propose(proposal("valid"), "change")
            with self.assertRaises(ValueError):
                self.ws.propose(client, "change")
            self.assertIsNone(self.ws.pending)
            self.assertEqual(self.ws.source, "x = 1\n")

    def test_save_protection_and_bom_crlf(self):
        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory) / "original.py"
            target = Path(directory) / "edited.py"
            raw = b"\xef\xbb\xbfx = 1\r\n"
            original.write_bytes(raw)
            self.ws.open(original)
            self.ws.propose(proposal("x = 2\n"), "change")
            self.ws.accept()
            with self.assertRaises(FileExistsError):
                self.ws.save_as(original)
            self.assertTrue(self.ws.dirty)
            self.ws.save_as(target)
            self.assertEqual(original.read_bytes(), raw)
            self.assertEqual(target.read_bytes(), b"\xef\xbb\xbfx = 2\r\n")
            self.assertFalse(self.ws.dirty)

    def test_dirty_buffer_guard(self):
        self.ws.propose(proposal("changed"), "change")
        self.ws.accept()
        with self.assertRaises(ValueError):
            self.ws.load("replacement")
        self.assertEqual(self.ws.source, "changed")

    def test_missing_newline_diff(self):
        self.ws.load("old")
        diff = self.ws.propose(proposal("new"), "change")
        self.assertIn("-old\n", diff)
        self.assertIn("+new\n", diff)
        self.assertIn("No newline at end of file", diff)

    def test_no_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "marker"
            code = "from pathlib import Path\nPath(" + repr(str(marker)) + ").touch()\n"
            self.ws.propose(proposal(code), "change")
            self.ws.accept()
            self.ws.save_as(Path(directory) / "generated.py")
            self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
