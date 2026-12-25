"""CPU-only conversational regression tests; no model downloads."""
import unittest
from plex_p7_chat import Conversation, format_metrics
from plex_p7_client import RequestError
from plex_p7_smoke import command
from plex_p7_client import Client


class FakeClient:
    def __init__(self):
        self.requests = []
        self.max_messages = 100
        self.stop = "eos"

    def generate(self, messages, on_delta, max_new_tokens):
        self.requests.append((list(messages), max_new_tokens))
        if len(messages) > self.max_messages:
            raise RequestError("Context exceeds 4096 token budget")
        if on_delta:
            on_delta("answer")
        return {"text": "answer", "stop": self.stop}


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeClient()
        self.chat = Conversation(self.client)

    def test_continuity_and_stream(self):
        chunks = []
        self.chat.ask("first", chunks.append)
        self.chat.ask("second")
        self.assertEqual(chunks, ["answer"])
        messages, limit = self.client.requests[-1]
        self.assertEqual([m["role"] for m in messages],
                         ["system", "user", "assistant", "user"])
        self.assertEqual(messages[1]["content"], "first")
        self.assertEqual(limit, 512)

    def test_trim_complete_turns(self):
        self.chat.ask("old")
        self.chat.ask("recent")
        self.client.max_messages = 4
        self.chat.ask("new")
        messages, _ = self.client.requests[-1]
        self.assertEqual([m["content"] for m in messages[1:]],
                         ["recent", "answer", "new"])
        self.assertEqual(len(self.chat.history), 4)

    def test_oversized_prompt_rejected(self):
        self.client.max_messages = 1
        with self.assertRaises(RequestError):
            self.chat.ask("too large")
        self.assertEqual(self.chat.history, [])

    def test_incomplete_not_retained(self):
        self.chat.ask("first")
        original = list(self.chat.history)
        for reason in ("length", "cancelled", "other"):
            self.client.stop = reason
            self.chat.ask("incomplete")
            self.assertEqual(self.chat.history, original)

    def test_reset_and_budget(self):
        self.chat.ask("first")
        self.chat.set_limit(1024)
        self.chat.reset()
        self.assertEqual(self.chat.history, [])
        self.assertIsNone(self.chat.last_result)
        self.chat.ask("fresh")
        self.assertEqual(len(self.client.requests[-1][0]), 2)
        self.assertEqual(self.client.requests[-1][1], 1024)
        for invalid in (0, 1025, True, "512"):
            with self.assertRaises(ValueError):
                self.chat.set_limit(invalid)

    def test_history_bound(self):
        for n in range(30):
            self.chat.ask(str(n))
        self.assertLessEqual(len(self.client.requests[-1][0]), 26)

    def test_metrics(self):
        text = format_metrics({"stop": "eos", "tokens_per_second": 36.44,
                               "peak_allocated_bytes": 5 * 1024**3,
                               "first_token_seconds": None})
        self.assertIn("36.44 tok/s", text)
        self.assertIn("5.00 GiB", text)
        self.assertNotIn("First token", text)

    def test_real_protocol_fake_engine(self):
        with Client(command()) as client:
            chat = Conversation(client)
            chunks = []
            self.assertEqual(chat.ask("first", chunks.append)["calls"], 1)
            self.assertEqual("".join(chunks), "hello 世界")
            self.assertEqual(chat.ask("second")["calls"], 2)
            self.assertEqual(len(chat.history), 4)
            chat.reset()
            self.assertEqual(chat.ask("fresh")["calls"], 3)


if __name__ == "__main__":
    unittest.main()
