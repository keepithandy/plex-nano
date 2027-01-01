"""Trusted fixtures for the isolated function judge. No GPU or model output."""
import ast
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import plex_p7_sandbox as sandbox
from plex_p7_judge import Unsupported, validate


class JudgePolicyTests(unittest.TestCase):
    def test_reject_unsupported_features_including_unreachable_code(self):
        for source in [
            "import sys\ndef f(x): return x",
            "def f(x):\n    if False: import sys\n    return x",
            "def f(x): return open('data')",
            "def f(x): print('pass')",
            "def f(x): return x.__class__",
            "def f(x): return x.format('data')",
            "def f(x): return x.upper",
            "def f(x): return x.real()",
            "def f(x): return __builtins__",
            "def f(x): return (lambda: x)()",
            "def f(x): return x\ndef g(x): return x",
            "def f(x):\n    def g(): return 0\n    return g()",
            "def f(x=print(1)): return x",
            "@print\ndef f(x): return x",
            "def f(x): return f(x)",
        ]:
            with self.subTest(source=source), self.assertRaises(Unsupported):
                validate(ast.parse(source))

    def test_setup_error_is_never_a_candidate_failure(self):
        with patch.object(Path, "is_file", return_value=True), \
                patch.object(sandbox.subprocess, "Popen") as launch:
            launch.return_value.wait.return_value = 1
            self.assertEqual(sandbox.run_fixture("print(1)"), {"status": "SANDBOX_UNAVAILABLE"})

    def test_only_trusted_program_is_launched(self):
        source = "def f(x): return 'fixture-marker'"
        with patch.object(sandbox, "_launch") as launch:
            sandbox.run_function(source, "f", [[1]])
            script, payload = launch.call_args.args
            self.assertNotIn(b"fixture-marker", script)
            self.assertEqual(json.loads(payload), [source, "f", [[1]]])


class IsolatedJudgeTests(unittest.TestCase):
    def check(self, source, status, calls=None):
        result = sandbox.run_function(source, "f", calls or [[2]])
        self.assertEqual(result["status"], "EXIT_OK", result)
        self.assertEqual(result["stderr"], "")
        reply = json.loads(result["stdout"])
        self.assertEqual(reply["status"], status)
        return reply.get("values")

    def test_trusted_calculations(self):
        self.assertEqual(self.check("def f(x): return x + 1", "returned"), [3])
        self.assertEqual(self.check("def f(x=3): return x", "returned", [[], [4]]), [3, 4])
        self.assertEqual(self.check("def f(x): return [v for v in x if v.isdigit()]",
                                    "returned", [["x²"]]), [["²"]])

    def test_failure_modes(self):
        self.check("def f(:", "syntax_error")
        self.check("def g(x): return x", "wrong_name")
        self.check("def f(x): return 1 // 0", "runtime_error")
        self.check("def f(x): return (x,)", "wrong_type")
        self.check("def f(x): x.append(1); return x", "mutated_input", [[[3]]])
        self.check("def f(x): print('pass')", "unsupported")
        self.check("def f(x): return open('/fixture.py')", "unsupported")
        self.check("def f(x): return 'a' * 300000000", "resource_limit")
        self.assertEqual(sandbox.run_function("def f(x): return 'a' * 25000",
                                              "f", [[1]])["status"], "OUTPUT_LIMIT")

    def test_cpu_limit(self):
        result = sandbox.run_function("def f(x):\n    while True: pass", "f", [[1]])
        self.assertEqual(result["status"], "EXECUTION_ERROR", result)
        self.assertIn(result["returncode"], (-9, 137))

    def test_process_thread_file_and_network_denied_by_filter(self):
        # Trusted probe uses the exact same filter as the evaluator.
        judge = Path(sandbox.__file__).with_name("plex_p7_judge.py").read_text()
        probe = """
import socket, _thread
lock_down()
for operation in (lambda: open('/fixture.py'), socket.socket, os.fork):
    try:
        result = operation()
    except PermissionError as exc:
        assert exc.errno == errno.EPERM
    else:
        os._exit(2)
try:
    _thread.start_new_thread(lambda: None, ())
except RuntimeError:
    pass
else:
    os._exit(3)
os.write(1, b'isolated')
"""
        result = sandbox.run_fixture(judge.split('if __name__ == "__main__":')[0] + probe)
        self.assertEqual(result["status"], "EXIT_OK", result)
        self.assertEqual(result["stdout"], "isolated")
