"""CPU-only subprocess tests for the actual P7 worker protocol."""
import sys
import unittest
from pathlib import Path

from plex_p7_client import Client, RequestError, WorkerError
from plex_p7_worker import serve


class FakeEngine:
    def __init__(self):
        self.calls = 0

    def generate(self, payload, stop, delta):
        self.calls += 1
        if payload.get("fail"):
            raise ValueError("fake rejection")
        delta("hello ")
        if payload.get("slow"):
            stop.wait(30)
        delta("世界")
        return {"text": "hello 世界", "calls": self.calls,
                "stop": "cancelled" if stop.is_set() else "eos"}


def command():
    return [sys.executable, str(Path(__file__).resolve()), "--fake"]


class ProtocolTests(unittest.TestCase):
    def test_persistent_stream_and_shutdown(self):
        with Client(command()) as client:
            self.assertEqual(client.request("health")["state"], "ready")
            for n in range(1, 21):
                chunks = []
                result = client.generate([{"role": "user", "content": "test"}], chunks.append)
                self.assertEqual(result["calls"], n)
                self.assertEqual("".join(chunks), result["text"])
                self.assertEqual(client.request("health")["state"], "ready")
        self.assertIsNotNone(client.process.poll())

    def test_rejection_does_not_destroy_session(self):
        with Client(command()) as client:
            with self.assertRaises(RequestError):
                client.request("generate", {"fail": True})
            self.assertEqual(client.request("health")["state"], "ready")

    def test_cancel_and_reuse(self):
        def interrupt(_):
            raise KeyboardInterrupt
        with Client(command()) as client:
            with self.assertRaises(KeyboardInterrupt):
                client.request("generate", {"slow": True}, on_delta=interrupt)
            self.assertEqual(client.request("health")["state"], "ready")
            self.assertEqual(client.request("generate")["calls"], 2)

    def test_timeout_terminates_child(self):
        client = Client(command())
        try:
            with self.assertRaises(WorkerError):
                client.request("generate", {"slow": True}, timeout=.2)
            self.assertTrue(client.closed.is_set())
            self.assertIsNotNone(client.process.poll())
        finally:
            client.close()

    def test_bad_startup(self):
        with self.assertRaises(WorkerError):
            Client([sys.executable, "-c", "print('not json')"], startup_timeout=3)


if __name__ == "__main__":
    if sys.argv[1:] == ["--fake"]:
        sys.exit(serve(sys.stdin, sys.stdout, FakeEngine))
    unittest.main()
