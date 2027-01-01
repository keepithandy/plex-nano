"""Offline experiment 002 evaluation. Each invocation collects at most one stage."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import uuid

from plex_p7_benchmark import FILE_MAP_INSTRUCTION
from plex_p7_compare import ResidentComparison
from plex_p7_functional import behavior
from plex_p7_policy_002 import PROBE, STANDARD, decision, grade_arm, paired
from plex_p7_report import MAX_REPORT
from plex_p7_stage_002 import (REVIEW_SHA, TRAIN_SHA, digest, inspect_stage, number, require)
from plex_p7_suite import DEVELOPMENT, DEVELOPMENT_SHA, ROOT, checked_bytes, decode
from plex_p7_worker import Engine, MODEL, REVISION

SOURCES = ("eval_002", "stage_002", "policy_002", "train", "functional", "report",
           "sandbox", "judge", "worker", "benchmark", "suite", "compare")
PROFILES = (STANDARD, PROBE)
PROBE_SHA = "2eec20e054082e5ad4669de1d1c422832617110714011b2c26b3e791355298fd"


def protocol():
    checked_bytes(ROOT / "training/p7/expanded-002.json", TRAIN_SHA)
    require(hashlib.sha256(FILE_MAP_INSTRUCTION.encode()).hexdigest() == PROBE_SHA, "Probe drift")
    return dict(schema="plex-p7-evaluation-002-v1", model=MODEL, revision=REVISION,
                training=TRAIN_SHA, development=DEVELOPMENT_SHA, review=REVIEW_SHA,
                decoding="greedy", context_limit=4096, output_limit=1024,
                python=platform.python_version(),
                packages={k: version(k) for k in ("torch", "peft", "transformers", "bitsandbytes",
                                                 "safetensors", "accelerate", "tokenizers")},
                source={s: digest(ROOT / "scripts" / f"plex_p7_{s}.py") for s in SOURCES},
                plan=digest(ROOT / "docs/PLEX-P7-002-TRAINING-PLAN.md"))


def requests(cases):
    for profile in PROFILES:
        for case in cases:
            if profile == PROBE and case["entry"] != "json":
                continue
            system = "Return only complete Python source, without Markdown or explanation."
            if case["entry"] == "json":
                system = (FILE_MAP_INSTRUCTION if profile == PROBE else
                          "Return only the requested JSON object, without Markdown.")
            yield dict(profile=profile, id=case["id"], messages=[
                {"role": "system", "content": system}, {"role": "user", "content": case["prompt"]}])


def encoded(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True) + "\n").encode()


def collect(path, header, cases, arms):
    client = ResidentComparison(Engine())
    with path.open("xb") as out:
        out.write(encoded(header))
        for label, adapter in arms.items():
            if adapter:
                client.select(Path(adapter["checkpoint"]), adapter["step"])
            require(client.engine.adapter == adapter, "Loaded wrong candidate")
            out.write(encoded(dict(arm=label, diagnostics=client.engine.diagnostics())))
            for request in requests(cases):
                result = client.generate(request["messages"], max_new_tokens=1024)
                require(result["adapter"] == adapter and result["model"] == MODEL
                        and result["revision"] == REVISION, "Response identity drift")
                out.write(encoded(dict(request=request, result=result)))
                out.flush()
        out.write(encoded({"complete": True}))


def validate_result(result, adapter, request, sizes):
    require(result["model"] == MODEL and result["revision"] == REVISION
            and encoded(result["adapter"]) == encoded(adapter), "Wrong response identity")
    require(isinstance(result["text"], str) and len(result["text"]) <= 65536
            and result["stop"] in ("eos", "length", "other", "cancelled"), "Invalid output")
    key = (request["profile"], request["id"])
    tokens = result["input_tokens"]
    length = result["generated_tokens"]
    require(type(tokens) is int and 0 < tokens <= 3072 and tokens == sizes.setdefault(key, tokens)
            and type(length) is int and 0 < length <= 1024, "Prompt or generation length mismatch")
    for field in ("elapsed_seconds", "first_token_seconds", "peak_reserved_bytes"):
        require(number(result[field]) and result[field] > 0, f"Invalid {field}")
    require(result["first_token_seconds"] <= result["elapsed_seconds"], "Latency mismatch")


def verify_raw(raw, header, cases, arms, sizes, hardware):
    lines = iter(raw.splitlines())

    def take():
        line = next(lines, None)
        require(line and len(line) <= 512 * 1024, "Incomplete or oversized record")
        return decode(line)

    require(encoded(take()) == encoded(header), "Experiment identity or history mismatch")
    outputs = {}
    for label, adapter in arms.items():
        record = take()
        diag = record["diagnostics"]
        require(record["arm"] == label and diag["adapter"] == adapter
                and diag["quantization"] == "NF4 double quant / BF16"
                and diag["context_limit"] == 4096 and diag["output_limit"] == 1024,
                "Candidate diagnostics mismatch")
        for key in ("gpu", "total_bytes"):
            require(diag[key] and diag[key] == hardware.setdefault(key, diag[key]), "GPU drift")
        group = outputs[label] = {p: [] for p in PROFILES}
        for request in requests(cases):
            row = take()
            require(row["request"] == request, "Prompt, case order or profile mismatch")
            validate_result(row["result"], adapter, request, sizes)
            group[request["profile"]].append(row["result"])
    require(take() == {"complete": True} and next(lines, None) is None, "Invalid footer")
    return outputs


def read_raw(path):
    with path.open("rb") as f:
        raw = f.read(MAX_REPORT+1)
    require(0 < len(raw) <= MAX_REPORT, "Empty or oversized report")
    return raw


def execute(run, action, checkpoint=None):
    """Rebuild prior decisions from raw responses, never trust supplied score summaries."""
    require((action == "stage") == (checkpoint is not None), "Only stage requires --checkpoint")
    pinned = protocol()
    dev = decode(checked_bytes(DEVELOPMENT, DEVELOPMENT_SHA))
    review_cases = decode(checked_bytes(ROOT / "benchmarks/p7/review-002.json", REVIEW_SHA))
    if action == "base":
        require(not run.exists(), "Choose a fresh run directory")
    else:
        require(run.is_dir() and (run / "manifest.json").is_file(), "Missing base manifest")
    if behavior("def probe(x): return x + 1", "probe", [([1], 2)]) != "pass":
        raise RuntimeError("Isolated judge probe failed")

    if action == "base":
        manifest = dict(protocol=pinned, run_id=uuid.uuid4().hex,
                        free_bytes=shutil.disk_usage(run.parent).free,
                        git_revision=subprocess.check_output(
                            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip())
        run.mkdir()
        with (run / "manifest.json").open("xb") as f:
            f.write(encoded(manifest))
    manifest = decode((run / "manifest.json").read_bytes())
    require(manifest["protocol"] == pinned, "Frozen environment, inputs or evaluator changed")
    chain = digest(run / "manifest.json")
    files = {p.name for p in run.iterdir()} - {"manifest.json"}
    current = {"action": "base"}
    parent = controls = None
    history, hardware, sizes = [], {}, {}
    while current["action"] in ("base", "stage", "review"):
        kind = current["action"]
        step = current.get("next_step")
        name = f"step-{step:04d}" if kind == "stage" else kind
        raw_path = run / f"{name}.jsonl"
        score_path = run / f"{name}.scores.json"
        fresh = raw_path.name not in files
        if fresh:
            require(not files, "Out-of-order or orphaned artifacts")
            if action == "verify":
                require(kind != "base", "Missing base comparison")
                return current
            require(action == kind, f"Next allowed evaluation: {kind}")
        else:
            files.remove(raw_path.name)
            raw = read_raw(raw_path)
            saved = decode(raw.splitlines()[0])
        if kind == "stage":
            path = checkpoint if fresh else saved["evidence"]["adapter"]["checkpoint"]
            parent = inspect_stage(path, step, parent)
        review = kind == "review"
        cases = review_cases if review else dev
        if review:
            sizes = {}
        arms = {}
        if kind != "stage":
            arms["base"] = None
        if parent:
            arms["adapter"] = parent["adapter"]
        header = dict(stage=name, previous_sha256=chain, evidence=parent,
                      dataset=REVIEW_SHA if review else DEVELOPMENT_SHA)
        if fresh:
            collect(raw_path, header, cases, arms)
            raw = read_raw(raw_path)
        outputs = verify_raw(raw, header, cases, arms, sizes, hardware)
        stats = {k: grade_arm(cases, group, review) for k, group in outputs.items()}
        if "base" in stats:
            controls = stats["base"]["grades"]
        transitions = {}
        if parent:
            candidate = stats["adapter"]["grades"]
            transitions = {f"{p}_vs_{q}": paired(controls[q], candidate[p])
                           for p in PROFILES for q in PROFILES}
            if not review:
                history.append((step, parent["dev_loss"], candidate[STANDARD]))
        current = decision(controls, history, stats["adapter"]["grades"][STANDARD] if review else None)
        if current["action"] == "review":
            current.update(locked_step=step, locked_sha256=parent["adapter"]["sha256"])
        score = dict(stage=name, raw_sha256=hashlib.sha256(raw).hexdigest(), decision=current,
                     metrics=stats, transitions=transitions, dev_loss=parent["dev_loss"] if parent else None)
        data = encoded(score)
        if score_path.name in files:
            files.remove(score_path.name)
            require(score_path.read_bytes() == data, "Stored score differs from verified responses")
        else:
            require(not files and (fresh or action == "verify"), "Verify missing score before continuing")
            with score_path.open("xb") as out:
                out.write(data)
        chain = hashlib.sha256(data).hexdigest()
        if fresh:
            return current
    require(not files and action == "verify", "Terminal decision. No more evaluation allowed")
    return current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["base", "stage", "review", "verify"])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    print(json.dumps(execute(args.run, args.action, args.checkpoint), indent=2))


if __name__ == "__main__":
    main()
