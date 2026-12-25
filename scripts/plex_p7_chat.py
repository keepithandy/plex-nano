"""In-memory conversational state for the P7 dashboard."""
from plex_p7_client import RequestError, safe_text


class Conversation:
    def __init__(self, client):
        self.client = client
        self.history = []
        self.limit = 512
        self.last_result = None

    def reset(self):
        self.history.clear()
        self.last_result = None

    def set_limit(self, limit):
        if type(limit) is not int or not 1 <= limit <= 1024:
            raise ValueError("Output budget must be 1..1024")
        self.limit = limit

    def ask(self, prompt, on_delta=None):
        system = {"role": "system", "content": "You are a precise coding assistant."}
        user = {"role": "user", "content": prompt}
        retained = self.history[-24:]
        while True:
            try:
                result = self.client.generate([system, *retained, user],
                                              on_delta, self.limit)
                break
            except RequestError as exc:
                if "Context exceeds 4096 token budget" not in str(exc) or not retained:
                    raise
                # Worker validates exact token count before generating any text.
                retained = retained[2:]
        self.last_result = result
        if result.get("stop") == "eos":
            self.history = retained + [user, {"role": "assistant", "content": result["text"]}]
        return result


def format_metrics(result):
    fields = [f"Stop: {safe_text(result.get('stop', 'unknown'))}"]
    for key, label, scale, unit in [
        ("input_tokens", "Input", 1, "tokens"),
        ("generated_tokens", "Output", 1, "tokens"),
        ("tokens_per_second", "Speed", 1, "tok/s"),
        ("first_token_seconds", "First token", 1, "s"),
        ("elapsed_seconds", "Elapsed", 1, "s"),
        ("peak_allocated_bytes", "Peak VRAM", 1024**3, "GiB"),
        ("peak_reserved_bytes", "Peak reserved", 1024**3, "GiB"),
    ]:
        value = result.get(key)
        if isinstance(value, (int, float)):
            fields.append(f"{label}: {value / scale:.2f} {unit}")
    return " | ".join(fields)
