"""Pilot benchmark: collect raw responses; never execute generated code."""
import argparse
import ast
import re
import hashlib
import json
import subprocess
from pathlib import Path
from plex_p7_client import Client

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/p7/pilot.json"

# Post-hoc development probe. No filenames, answers or counts from the oracle.
FILE_MAP_INSTRUCTION = (
    "Return one JSON object and nothing else. Give each changed file its own key, "
    "spelled exactly as in the request. Omit unchanged files. Each value must be "
    "a JSON string containing only that file's complete updated Python source. "
    "Never put a filename header or another file's code inside a value. Preserve "
    "all unrelated text. Encode each newline as \\n and end each file with exactly "
    "one newline. No Markdown."
)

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


def refined_score(case, result):
    """Separate formatting and structural equivalence; never execute code."""
    if result.get("stop") != "eos":
        return {"format": "incomplete", "structural": "incomplete"}
    raw = result["text"].strip()
    match = re.fullmatch(r"\x60{3}(?:python|json)?\s*\n(.*?)\n\x60{3}", raw, re.S)
    answer = match.group(1) if match else raw
    def tree(source):
        return ast.dump(ast.parse(source), include_attributes=False)
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = value
        return obj
    try:
        if case["entry"] == "json":
            actual = json.loads(answer, object_pairs_hook=unique)
            expected = case["expected"]
            equivalent = isinstance(actual, dict) and actual.keys() == expected.keys() and all(
                isinstance(actual[k], str) and tree(actual[k]) == tree(expected[k]) for k in expected)
        elif case["entry"] == "exact":
            equivalent = tree(answer) == tree(case["expected"])
        else:
            tree(answer)
            equivalent = None
        return {"format": "fail" if match else "pass",
                "structural": "pending_functional_review" if equivalent is None else ("pass" if equivalent else "fail")}
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return {"format": "fail", "structural": "fail"}


def run(client, cases, *, file_map_probe=False):
    for case in cases:
        instruction = "Return only complete Python source, without Markdown or explanation."
        if case["entry"] == "json":
            instruction = (FILE_MAP_INSTRUCTION if file_map_probe
                           else "Return only the requested JSON object, without Markdown.")
        result = client.generate([
            {"role": "system", "content": instruction},
            {"role": "user", "content": case["prompt"]},
        ], max_new_tokens=1024)
        yield {"id": case["id"], "category": case["category"],
               "score": score(case, result), "refined": refined_score(case, result), "result": result}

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
                print(row["id"], row["score"], row["refined"], flush=True)
            write({"type": "summary", "counts": counts, "total": len(cases)})
            print(counts)

if __name__ == "__main__":
    main()
