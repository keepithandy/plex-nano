"""Trusted regression fixtures; never execute model output."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import plex_p7_sandbox as sandbox


class SandboxUnitTests(unittest.TestCase):
    def test_reject_oversized_source(self):
        self.assertEqual(sandbox.run_fixture("x" * (sandbox.MAX_SOURCE + 1)),
                         {"status": "REJECTED"})

    def test_missing_runtime_fails_closed(self):
        with patch.object(Path, "is_file", return_value=False), \
                patch.object(sandbox.subprocess, "Popen") as launch:
            self.assertEqual(sandbox.run_fixture("print(1)"),
                             {"status": "SANDBOX_UNAVAILABLE"})
            launch.assert_not_called()

    def test_launch_failure(self):
        with patch.object(Path, "is_file", return_value=True), \
                patch.object(sandbox.subprocess, "Popen", side_effect=OSError):
            self.assertEqual(sandbox.run_fixture("print(1)"),
                             {"status": "SANDBOX_UNAVAILABLE"})


class SandboxRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not sandbox.probe():
            raise RuntimeError("Required sandbox probe failed; runtime gate not verified")

    def assert_fixture(self, source):
        result = sandbox.run_fixture(source)
        self.assertEqual(result["status"], "EXIT_OK", result)

    def test_probe(self):
        self.assertTrue(sandbox.probe())

    def test_host_file_hidden(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "host-only"
            path.write_text("sentinel")
            self.assert_fixture(f"import os\nassert not os.path.exists({str(path)!r})")
            self.assertEqual(path.read_text(), "sentinel")

    def test_read_only_fixture(self):
        self.assert_fixture("import os\nassert os.statvfs('/fixture.py').f_flag & os.ST_RDONLY")

    def test_environment(self):
        with patch.dict(os.environ, {"PLEX_TEST_SECRET": "sentinel"}):
            self.assert_fixture("import os\nassert 'PLEX_TEST_SECRET' not in os.environ")

    def test_network_interfaces(self):
        self.assert_fixture("import socket\nassert {n for _, n in socket.if_nameindex()} <= {'lo'}")

    def test_resource_limits(self):
        self.assert_fixture("""import resource
for kind, limit in [(resource.RLIMIT_CPU, 2),
                    (resource.RLIMIT_AS, 268435456),
                    (resource.RLIMIT_FSIZE, 16384),
                    (resource.RLIMIT_NPROC, 1),
                    (resource.RLIMIT_NOFILE, 32),
                    (resource.RLIMIT_CORE, 0)]:
    assert resource.getrlimit(kind) == (limit, limit)
""")

    def test_memory_enforcement(self):
        self.assert_fixture("""try:
    data = bytearray(300 * 1024 * 1024)
except MemoryError:
    pass
else:
    raise AssertionError("memory limit not enforced")
""")

    def test_wall_timeout(self):
        self.assertEqual(sandbox.run_fixture("import time; time.sleep(10)")["status"], "TIMEOUT")

    def test_cpu_enforcement(self):
        result = sandbox.run_fixture("while True: pass")
        self.assertEqual(result["status"], "EXECUTION_ERROR", result)
        self.assertNotEqual(result["returncode"], 0)

    def test_output_limit(self):
        self.assertEqual(sandbox.run_fixture("print('x' * 32768)")["status"], "OUTPUT_LIMIT")

    def test_execution_failure(self):
        self.assertEqual(sandbox.run_fixture("raise ValueError('fixture')")["status"], "EXECUTION_ERROR")

    def test_temporary_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(tempfile, "tempdir", directory):
                self.assert_fixture("print(1)")
                self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
