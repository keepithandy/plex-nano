"""Verify a complete P7 comparison and score it offline. Never load weights here."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess

from plex_p7_benchmark import DATA, FILE_MAP_INSTRUCTION, ROOT
from plex_p7_functional import InfrastructureError, assess, behavior
from plex_p7_suite import (CONFIG_SHA, DEVELOPMENT, DEVELOPMENT_SHA, PILOT_SHA,
                           TRAINING_SHA, WEIGHTS, checked_bytes, decode)
from plex_p7_worker import MODEL, REVISION

SUITES = {DEVELOPMENT_SHA: DEVELOPMENT, PILOT_SHA: DATA}
CANDIDATES = {"base": None, **{f"checkpoint-{step:04d}": step for step in WEIGHTS}}
MAX_REPORT = 32 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(raw):
    """Validate the complete run before launching even the first candidate."""
    require(len(raw) <= MAX_REPORT, "Oversized input report")
    rows = iter(raw.splitlines())

    def take(kind, candidate=None):
        line = next(rows, None)
        require(line and len(line) <= 262144, f"Missing or oversized {kind}")
        row = decode(line)
        require(isinstance(row, dict) and row.get("type") == kind
                and row.get("candidate") == candidate, f"Expected {kind} for {candidate}")
        return row

    meta = take("metadata")
    digest = meta["dataset_sha256"]
    require(digest in SUITES, "Unknown benchmark digest")
    cases = decode(checked_bytes(SUITES[digest], digest))
    if meta.get("profile") == "file-map-v1":
        require(digest == DEVELOPMENT_SHA and meta.get("file_map_instruction") ==
                FILE_MAP_INSTRUCTION, "Unexpected file-map probe")
        cases = [c for c in cases if c["category"] == "multifile"]
    else:
        require(meta.get("profile", "standard") == "standard"
                and meta.get("file_map_instruction") is None, "Unexpected prompt profile")
    require(meta["case_ids"] == [c["id"] for c in cases], "Case order mismatch")
    require(meta["model"] == MODEL and meta["base_revision"] == REVISION
            and meta["context_limit"] == 4096 and meta["output_limit"] == 1024
            and meta["decoding"] == "greedy"
            and re.fullmatch("[a-f0-9]{40}", meta["revision"]), "Unexpected generation settings")
    pinned = (meta.get("training_sha256") == TRAINING_SHA
              and meta.get("adapter_config_sha256") == CONFIG_SHA)
    # The original eight-case CLI ran before configuration pinning was added.
    legacy_pilot = (digest == PILOT_SHA and "training_sha256" not in meta
                    and "adapter_config_sha256" not in meta)
    require(pinned or legacy_pilot, "Missing or incorrect experiment identity")
    adapters = meta["checkpoints"]
    require(len(adapters) == len(WEIGHTS), "Incomplete checkpoints")
    for step, adapter in zip(WEIGHTS, adapters):
        require(type(adapter["step"]) is int and adapter["step"] == step
                and adapter["revision"] == REVISION and adapter["sha256"] == WEIGHTS[step],
                f"Unknown adapter for step {step}")
    input_sizes = {}
    groups = {}
    for label, adapter in zip(CANDIDATES, [None, *adapters]):
        record = take("candidate", label)
        require(record["adapter"] == adapter and record["diagnostics"]["adapter"] == adapter,
                "Candidate identity mismatch")
        results = []
        for case in cases:
            row = take("response", label)
            require(row["id"] == case["id"] and row["category"] == case["category"],
                    "Unexpected response order or category")
            result = row["result"]
            require(result["model"] == MODEL and result["revision"] == REVISION
                    and result["adapter"] == adapter, "Response identity mismatch")
            require(isinstance(result["text"], str) and len(result["text"]) <= 65536
                    and result["stop"] in ("eos", "length", "cancelled", "other"),
                    "Invalid response")
            tokens = result["input_tokens"]
            require(type(tokens) is int and 0 < tokens <= 3072
                    and tokens == input_sizes.setdefault(case["id"], tokens),
                    "Unexpected prompt size")
            length = result["generated_tokens"]
            require(type(length) is int and 0 < length <= 1024, "Invalid generation length")
            for field in ("elapsed_seconds", "first_token_seconds", "peak_reserved_bytes"):
                value = result[field]
                require(type(value) in (int, float) and math.isfinite(value) and value > 0,
                        f"Invalid {field}")
            require(result["first_token_seconds"] <= result["elapsed_seconds"],
                    "Invalid first-token latency")
            results.append(result)
        summary = take("candidate_summary", label)
        require(summary["total"] == len(cases) and summary["incomplete"] ==
                sum(r["stop"] != "eos" for r in results), "Invalid completion summary")
        groups[label] = results
    end = take("complete")
    require(end["candidates"] == len(groups) and end["responses"] == len(groups) * len(cases)
            and next(rows, None) is None, "Invalid report footer")
    return meta, cases, groups


def summarize(cases, results, grades):
    def counts(metric):
        values = [g[metric] for g in grades if g[metric] is not None]
        return {"passed": sum(v is True or v == "pass" for v in values), "total": len(values)}
    total_tokens = sum(r["generated_tokens"] for r in results)
    seconds = sum(r["elapsed_seconds"] for r in results)
    return {
        "eos": sum(r["stop"] == "eos" for r in results),
        "json_format": sum(g["format"] for c, g in zip(cases, grades) if c["entry"] == "json"),
        **{k: counts(k) for k in ("format", "exact", "structural", "functional")},
        "outcomes": dict(Counter(g["functional"].split("@")[0] for g in grades
                                 if g["functional"] is not None)),
        "by_category": {
            category: sum(g["functional"] == "pass" for c, g in zip(cases, grades)
                          if c["category"] == category)
            for category in sorted({c["category"] for c, g in zip(cases, grades)
                                    if g["functional"] is not None})
        },
        "generated_tokens": total_tokens,
        "tokens_per_second": round(total_tokens / seconds, 3),
        "elapsed_seconds": round(seconds, 3),
        "median_latency_ms": round(statistics.median(r["elapsed_seconds"] for r in results) * 1000),
        "median_first_token_ms": round(statistics.median(r["first_token_seconds"] for r in results) * 1000),
        "peak_reserved_bytes": max(r["peak_reserved_bytes"] for r in results),
    }


def score_report(raw, revision):
    meta, cases, groups = verify(raw)
    if behavior("def probe(x): return x + 1", "probe", [([1], 2)]) != "pass":
        raise InfrastructureError("Required isolated judge probe failed")
    report = {
        "schema": "plex-p7-comparison-v1", "suite": SUITES[meta["dataset_sha256"]].name,
        "profile": meta.get("profile", "standard"),
        "dataset_sha256": meta["dataset_sha256"], "input_sha256": hashlib.sha256(raw).hexdigest(),
        "generation_revision": meta["revision"], "scorer_revision": revision,
        "model": MODEL, "base_revision": REVISION,
        "config_pinned": meta.get("adapter_config_sha256") == CONFIG_SHA,
        "isolation": "bubblewrap-seccomp-single-process-v1",
        "candidates": {},
    }
    base_passes = set()
    for label, results in groups.items():
        grades = [assess(c, r) for c, r in zip(cases, results)]
        stats = summarize(cases, results, grades)
        passed = {c["id"] for c, g in zip(cases, grades) if g["functional"] == "pass"}
        if label == "base":
            base_passes = passed
        stats["gained_vs_base"] = sorted(passed - base_passes)
        stats["lost_vs_base"] = sorted(base_passes - passed)
        stats["adapter_sha256"] = WEIGHTS.get(CANDIDATES[label])
        stats["cases"] = {c["id"]: g for c, g in zip(cases, grades)}
        report["candidates"][label] = stats
        print(label, "functional", stats["functional"], "format", stats["format"],
              "exact", stats["exact"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new score report path")
    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       text=True).strip()
    with args.input.open("rb") as source:
        report = score_report(source.read(MAX_REPORT + 1), revision)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
