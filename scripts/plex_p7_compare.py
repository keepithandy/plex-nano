"""Compare explicit local checkpoints without training or executing generated code."""
import argparse
import hashlib
import json
import os
import subprocess
import threading
from pathlib import Path

from plex_p7_benchmark import DATA, FILE_MAP_INSTRUCTION, ROOT, run
from plex_p7_suite import (CONFIG_SHA, DEVELOPMENT_SHA, PILOT_SHA, TRAINING_SHA,
                           check_checkpoint, decode)
from plex_p7_worker import Engine, MODEL, REVISION, validate_adapter

STEPS = (10, 30, 50, 90, 100)


class ResidentComparison:
    def __init__(self, engine, *, experiment_001=False):
        self.engine = engine
        self.experiment_001 = experiment_001
        self.base = engine.model
        if engine.adapter is not None:
            raise ValueError("Comparison must start with the base model")

    def select(self, checkpoint, expected_step):
        from peft import PeftModel
        path, identity = validate_adapter(checkpoint)
        if identity["step"] != expected_step:
            raise ValueError("Checkpoint step mismatch")
        if self.experiment_001:
            check_checkpoint(path, identity)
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


def compare(client, cases, checkpoints, write, identities, *, file_map_probe=False):
    for step, checkpoint in [(None, None), *checkpoints]:
        if checkpoint is not None:
            client.select(checkpoint, step)
        label = "base" if step is None else f"checkpoint-{step:04d}"
        identity = client.engine.adapter
        if identity != (None if step is None else identities[step]):
            raise RuntimeError("Candidate identity differs from preflight")
        write({"type": "candidate", "candidate": label, "adapter": identity,
               "diagnostics": client.engine.diagnostics()})
        counts = {}
        incomplete = 0
        json_valid = 0
        json_total = 0
        by_id = {case["id"]: case for case in cases}
        for row in run(client, cases, file_map_probe=file_map_probe):
            result = row["result"]
            if (result.get("adapter") != identity or result.get("model") != MODEL
                    or result.get("revision") != REVISION):
                raise RuntimeError("Generation identity mismatch")
            incomplete += result["stop"] != "eos"
            validity = None
            if by_id[row["id"]]["entry"] == "json":
                json_total += 1
                try:
                    json.loads(result["text"], parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
                    validity = True
                except ValueError:
                    validity = False
                json_valid += validity
            counts[row["score"]] = counts.get(row["score"], 0) + 1
            write({"type": "response", "candidate": label, **row,
                   "json_valid": validity, "functional": "pending_functional_evaluator"})
        write({"type": "candidate_summary", "candidate": label,
               "counts": counts, "total": len(cases), "incomplete": incomplete,
               "json_valid": json_valid, "json_total": json_total})
    write({"type": "complete", "candidates": 1 + len(checkpoints),
           "responses": len(cases) * (1 + len(checkpoints))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--experiment-001", action="store_true",
                        help="Require the recorded QLoRA run and a frozen P7 suite")
    parser.add_argument("--file-map-probe", action="store_true",
                        help="Post-hoc prompt diagnostic on the 20 development multi-file cases")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    raw = args.dataset.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if args.experiment_001 and digest not in (DEVELOPMENT_SHA, PILOT_SHA):
        parser.error("Unknown experiment 001 evaluation dataset")
    cases = decode(raw)
    if args.file_map_probe:
        if not args.experiment_001 or digest != DEVELOPMENT_SHA:
            parser.error("--file-map-probe needs --experiment-001 and development-001.json")
        cases = [c for c in cases if c["category"] == "multifile"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected nonempty case list")
    ids = [case["id"] for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate case IDs")
    checkpoints = [(step, args.checkpoint_root / f"checkpoint-{step:04d}")
                   for step in STEPS]
    identities = []
    for step, path in checkpoints:
        adapter, identity = validate_adapter(path)
        if identity["step"] != step:
            raise ValueError("Checkpoint step mismatch")
        if args.experiment_001:
            check_checkpoint(adapter, identity)
        identities.append(identity)
    revision = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    with args.output.open("x", encoding="utf-8") as out:
        def write(record):
            out.write(json.dumps(record, ensure_ascii=True) + "\n")
            out.flush()
            if record["type"] in {"candidate_summary", "complete"}:
                print(record, flush=True)
        write({"type": "metadata", "revision": revision,
               "dataset_sha256": digest,
               "profile": "file-map-v1" if args.file_map_probe else "standard",
               "file_map_instruction": FILE_MAP_INSTRUCTION if args.file_map_probe else None,
               "training_sha256": TRAINING_SHA if args.experiment_001 else None,
               "adapter_config_sha256": CONFIG_SHA if args.experiment_001 else None,
               "model": MODEL, "base_revision": REVISION,
               "checkpoints": identities, "context_limit": 4096,
               "output_limit": 1024, "decoding": "greedy",
               "case_ids": ids, "functional": "pending"})
        compare(ResidentComparison(Engine(), experiment_001=args.experiment_001),
                cases, checkpoints, write, {i["step"]: i for i in identities},
                file_map_probe=args.file_map_probe)


if __name__ == "__main__":
    main()
