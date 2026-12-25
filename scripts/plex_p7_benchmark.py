"""Pilot benchmark: collect raw responses; never execute generated code."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from plex_p7_client import Client

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/p7/pilot.json"

def score(case, result):
    if result.get("stop") != "eos":
        return "incomplete"
    answer = result["text"]
    if case["entry"] == "exact":
        return "pass" if answer.rstrip("\n") == case["expected"].rstrip("\n") else "fail"
    if case["entry"] == "json":
        try:
            return "pass" if json.loads(answer) == case["expected"] else "fail"
        except ValueError:
            return "fail"
    return "pending_functional_review"

def run(client, cases):
    for case in cases:
        instruction = "Return only complete Python source, without Markdown or explanation."
        if case["entry"] == "json":
            instruction = "Return only the requested JSON object, without Markdown."
        result = client.generate([
            {"role": "system", "content": instruction},
            {"role": "user", "content": case["prompt"]},
        ], max_new_tokens=1024)
        yield {"id": case["id"], "category": case["category"],
               "score": score(case, result), "result": result}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw = DATA.read_bytes()
    cases = json.loads(raw)
    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    with args.output.open("x", encoding="utf-8") as out:
        with Client() as client:
            def write(record):
                out.write(json.dumps(record, ensure_ascii=True) + "\n")
                out.flush()
            write({"type": "metadata", "revision": revision, "dataset_sha256": hashlib.sha256(raw).hexdigest(),
                   "identity": client.identity, "diagnostics": client.request("diagnostics"),
                   "output_limit": 1024, "context_limit": 4096})
            counts = {}
            for row in run(client, cases):
                write(row)
                counts[row["score"]] = counts.get(row["score"], 0) + 1
                print(row["id"], row["score"], flush=True)
            write({"type": "summary", "counts": counts, "total": len(cases)})
            print(counts)

if __name__ == "__main__":
    main()
