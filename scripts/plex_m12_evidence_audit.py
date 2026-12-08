"""Read-only audit of saved M12-A evidence; no model, torch or optimizer."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

REPORT_SHA = "4d667c562e76e5bb390bf48653d72825c6d73dfafc750e81569586834c837ca6"
ROWS_SHA = "6d4bc41f5d3ce8eaf32ccdda50983ca168bbe65c38d2667c6a92b7242c2ca48d"
CHECKPOINT = "d7a7776de86230320f6e0e48b07dc76761c3d42ac80e4c330839e47c9ffc93dd"
TOKENIZER = "9feef87bdf5fc28b3315df589e4e0b8ffcf5f40b18a4c357c91759182340a2e2"
TEMPLATES = ("m11-trained", "console-general")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def decode(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_receipt(folder, name, limit):
    p = folder / name
    require(not p.is_symlink() and p.is_file(), "Missing or nonregular " + name)
    with p.open("rb") as stream:
        raw = stream.read(limit + 1)
    require(len(raw) <= limit, "Oversized " + name)
    return raw


def recompute(rows):
    expected = {(template, split, digit): f"m11-{split}-{name}-{digit}"
                for template in TEMPLATES
                for split, name in (("train", "score"), ("probe-only", "value"))
                for digit in ("0", "1")}
    require(len(rows) == len(expected), "Expected eight contexts")
    seen = {}
    for row in rows:
        key = (row["template"], row["split"], row["digit"])
        require(key in expected and key not in seen and row["id"] == expected[key],
                "Unexpected or duplicate frozen context")
        require(row["checkpointSha256"] == CHECKPOINT, "Row checkpoint mismatch")
        n, p = row["answerTokens"], row["promptTokens"]
        require(type(n) is int and 1 <= n <= 95 and type(p) is int
                and p > 0 and p + n <= 1024, "Token budget mismatch")
        s = row["scores"]
        tokens = s["tokens"]
        require(type(tokens) is list and len(tokens) == n + 1, "Token row count mismatch")
        require(s["teacherForced"] is True and s["autonomousGenerationPerformed"] is False,
                "Scoring mode mismatch")
        for i, t in enumerate(tokens):
            gold, greedy, rank = t["goldId"], t["fittedGreedyId"], t["goldRank"]
            require(type(gold) is int and type(greedy) is int and type(rank) is int
                    and 3 <= gold < 32768 and 3 <= greedy < 32768
                    and 1 <= rank <= 32765 and (gold == 3) == (i == n)
                    and (gold != greedy or rank == 1), "Invalid token identity or rank")
            require(all(finite(t[k]) for k in ("goldNegativeLogProbability",
                    "goldMinusEosLogit", "eosMinusBestCodeLogit"))
                    and t["goldNegativeLogProbability"] >= 0, "Invalid token metric")
        derived = {
            "targetTokensPlusEos": n + 1,
            "goldGreedyMatches": sum(t["goldId"] == t["fittedGreedyId"] for t in tokens),
            "meanFittedGoldNll": round(sum(t["goldNegativeLogProbability"] for t in tokens) / len(tokens), 5),
            "firstTargetTokenRank": tokens[0]["goldRank"],
            "eosGoldRankAtGoldEnd": tokens[-1]["goldRank"],
            "prematureEosSteps": sum(t["fittedGreedyId"] == 3 for t in tokens[:-1]),
        }
        require(all(s[k] == v for k, v in derived.items()), "Case score mismatch")
        pos, ids = row["sourceContrastPosition"], row["sourceContrastTokenIds"]
        require(type(pos) is int and 0 <= pos < n and set(ids) == {"score", "value"}
                and all(type(v) is int and 4 <= v < 32768 for v in ids.values())
                and ids["score"] != ids["value"]
                and tokens[pos]["goldId"] == ids["score" if key[1] == "train" else "value"]
                and finite(row["valueMinusScoreLogit"]), "Contrast identity mismatch")
        seen[key] = row
    groups, contrasts, premature = {}, {}, {}
    for template in TEMPLATES:
        for split in ("train", "probe-only"):
            cases = [seen[template, split, digit]["scores"] for digit in ("0", "1")]
            label = template + "/" + split
            groups[label] = {
                "cases": 2,
                "meanFittedGoldNll": round(sum(c["meanFittedGoldNll"] for c in cases) / 2, 4),
                "firstTokenEosCases": sum(c["tokens"][0]["fittedGreedyId"] == 3 for c in cases),
                "allGoldGreedyTokens": sum(c["goldGreedyMatches"] == c["targetTokensPlusEos"] for c in cases),
            }
            premature[label] = sum(c["prematureEosSteps"] for c in cases)
        switches = 0
        for digit in ("0", "1"):
            a, b = (seen[template, split, digit] for split in ("train", "probe-only"))
            require(a["sourceContrastPosition"] == b["sourceContrastPosition"]
                    and a["sourceContrastTokenIds"] == b["sourceContrastTokenIds"],
                    "Matched contrast disagrees")
            switches += int(a["valueMinusScoreLogit"] < 0 < b["valueMinusScoreLogit"])
        contrasts[template] = {"switchedPreferencePairs": switches, "pairs": 2}
    for split in ("train", "probe-only"):
        for digit in ("0", "1"):
            a, b = (seen[template, split, digit] for template in TEMPLATES)
            require([t["goldId"] for t in a["scores"]["tokens"]] ==
                    [t["goldId"] for t in b["scores"]["tokens"]], "Target changed between prompts")
    return {"groups": groups, "sourceContrasts": contrasts,
            "trainingPerformed": False, "modelImprovementClaimed": False}, premature


def audit(folder, report_sha=REPORT_SHA, rows_sha=ROWS_SHA):
    require(not folder.is_symlink() and folder.is_dir(), "Invalid evidence directory")
    report_bytes = read_receipt(folder, "report.json", 65536)
    raw = read_receipt(folder, "rows.jsonl", 2 * 1024 * 1024)
    require(sha(report_bytes) == report_sha and sha(raw) == rows_sha, "Evidence SHA-256 mismatch")
    report = decode(report_bytes)
    require(report["protocol"] == "plex-m12-a-m11-teacher-forcing-v1"
            and report["checkpointSha256"] == CHECKPOINT and report["tokenizerSha256"] == TOKENIZER
            and report["responsesSha256"] == rows_sha and report["cases"] == 4
            and report["scoredContexts"] == 8 and report["prompts"] == list(TEMPLATES)
            and report["scoring"] == "gold-prefix-fitted-vocabulary-next-token-logit-v1"
            and re.fullmatch(r"[0-9a-f]{64}", report["m11FrozenPromptSha256"]),
            "Receipt identity mismatch")
    for flag in ("autonomousGenerationPerformed", "trainingPerformed", "optimizerCreated",
                 "checkpointWrites", "finalHoldoutAccessed"):
        require(report[flag] is False, "Unsafe receipt flag: " + flag)
    require(report["teacherForced"] is True and report["goldTargetSuppliedToModel"] is True,
            "Teacher-forcing receipt mismatch")
    require(raw.endswith(b"\n"), "Incomplete JSONL")
    summary, premature = recompute([decode(line) for line in raw.splitlines()])
    require(report["summary"] == summary, "Report aggregate mismatch")
    return {"status": "saved-receipts-recomputed", "reportSha256": report_sha,
            "rowsSha256": rows_sha, "summary": summary, "prematureEosSteps": premature,
            "checkpointSha256Reported": CHECKPOINT, "tokenizerSha256Reported": TOKENIZER,
            "frozenPromptSha256Reported": report["m11FrozenPromptSha256"],
            "rawLogitsAvailable": False, "checkpointBytesRehashed": False,
            "gpuExecutionIndependentlyVerified": False, "trainingAuthorized": False,
            "finalHoldoutAccessed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.evidence_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
