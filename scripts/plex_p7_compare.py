"""Compare explicit local checkpoints without training or executing generated code."""
import argparse
import hashlib
import json
import subprocess
import threading
from pathlib import Path

from plex_p7_benchmark import DATA, ROOT, run
from plex_p7_worker import Engine, MODEL, REVISION, validate_adapter

STEPS = (10, 30, 50, 90, 100)


class ResidentComparison:
    def __init__(self, engine):
        self.engine = engine
        self.base = engine.model
        if engine.adapter is not None:
            raise ValueError("Comparison must start with the base model")

    def select(self, checkpoint, expected_step):
        from peft import PeftModel
        path, identity = validate_adapter(checkpoint)
        if identity["step"] != expected_step:
            raise ValueError("Checkpoint step mismatch")
        if self.engine.adapter is not None:
            # Unload without merging: retain the original quantized weights.
            self.engine.model = self.engine.model.unload()
            self.engine.adapter = None
        if self.engine.model is not self.base:
            raise RuntimeError("Resident foundation identity changed")
        self.engine.model = PeftModel.from_pretrained(
            self.base, str(path), is_trainable=False, local_files_only=True)
        self.engine.adapter = identity
        for parameter in self.engine.model.parameters():
            parameter.requires_grad_(False)
        self.engine.model.eval()

    def generate(self, messages, max_new_tokens=1024):
        return self.engine.generate(
            {"messages": messages, "max_new_tokens": max_new_tokens},
            threading.Event(), lambda _: None)


def compare(client, cases, checkpoints, write):
    for step, checkpoint in [(None, None), *checkpoints]:
        if checkpoint is not None:
            client.select(checkpoint, step)
        label = "base" if step is None else f"checkpoint-{step:04d}"
        identity = client.engine.adapter
        write({"type": "candidate", "candidate": label, "adapter": identity,
               "diagnostics": client.engine.diagnostics()})
        counts = {}
        for row in run(client, cases):
            result = row["result"]
            if (result.get("adapter") != identity or result.get("model") != MODEL
                    or result.get("revision") != REVISION):
                raise RuntimeError("Generation identity mismatch")
            counts[row["score"]] = counts.get(row["score"], 0) + 1
            write({"type": "response", "candidate": label, **row,
                   "functional": "pending_functional_evaluator"})
        write({"type": "candidate_summary", "candidate": label,
               "counts": counts, "total": len(cases)})
    write({"type": "complete", "candidates": 1 + len(checkpoints),
           "responses": len(cases) * (1 + len(checkpoints))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw = args.dataset.read_bytes()
    cases = json.loads(raw)
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected nonempty case list")
    ids = [case["id"] for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate case IDs")
    checkpoints = [(step, args.checkpoint_root / f"checkpoint-{step:04d}")
                   for step in STEPS]
    identities = []
    for step, path in checkpoints:
        _, identity = validate_adapter(path)
        if identity["step"] != step:
            raise ValueError("Checkpoint step mismatch")
        identities.append(identity)
    revision = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    with args.output.open("x", encoding="utf-8") as out:
        def write(record):
            out.write(json.dumps(record, ensure_ascii=True) + "\n")
            out.flush()
        write({"type": "metadata", "revision": revision,
               "dataset_sha256": hashlib.sha256(raw).hexdigest(),
               "model": MODEL, "base_revision": REVISION,
               "checkpoints": identities, "context_limit": 4096,
               "output_limit": 1024, "decoding": "greedy",
               "case_ids": ids, "functional": "pending"})
        compare(ResidentComparison(Engine()), cases, checkpoints, write)


if __name__ == "__main__":
    main()
