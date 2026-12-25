"""Score P7 source edits and typed behavior independently of the generation worker."""
import ast
import json
import re

from plex_p7_sandbox import run_function
from plex_p7_suite import decode

FENCE = re.compile(r"\x60{3}(?:python|json)?[ \t]*\r?\n(.*?)\r?\n\x60{3}", re.S)
FAILURES = {"syntax_error", "unsupported", "runtime_error", "wrong_type",
            "wrong_name", "resource_limit", "mutated_input"}


class InfrastructureError(RuntimeError):
    """No score is valid if the isolation or result protocol failed."""


def same_value(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(map(same_value, actual, expected))
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            same_value(actual[key], expected[key]) for key in expected)
    return actual == expected


def behavior(source, name, vectors):
    """The child never sees expected results. Only the parent can award a pass."""
    if not vectors:
        raise ValueError("No behavioral checks")
    result = run_function(source, name, [args for args, _ in vectors])
    status = result["status"]
    if status in ("TIMEOUT", "OUTPUT_LIMIT", "REJECTED"):
        return status.lower()
    if status == "EXECUTION_ERROR" and result.get("returncode") in (-9, 137):
        return "resource_limit"
    if status != "EXIT_OK" or result["stderr"]:
        raise InfrastructureError(f"Judge unavailable or failed ({status})")
    try:
        reply = decode(result["stdout"])
    except (ValueError, RecursionError) as exc:
        raise InfrastructureError("Malformed judge output") from exc
    if isinstance(reply, dict) and set(reply) == {"status"} and reply["status"] in FAILURES:
        return reply["status"]
    if not (isinstance(reply, dict) and set(reply) == {"status", "values"}
            and reply["status"] == "returned" and isinstance(reply["values"], list)
            and len(reply["values"]) == len(vectors)):
        raise InfrastructureError("Invalid judge protocol")
    for i, (actual, (_, expected)) in enumerate(zip(reply["values"], vectors)):
        if not same_value(actual, expected):
            return f"wrong_answer@{i + 1}"
    return "pass"


def tree(source):
    try:
        parsed = ast.parse(source)
        if parsed.body:
            return ast.dump(parsed, include_attributes=False)
    except (ValueError, SyntaxError, RecursionError):
        pass
    return None


def assess(case, result):
    """Score a response. Null marks a metric outside this case's scope."""
    multi = case["entry"] == "json"
    edit = case["entry"] == "exact"
    relevant = "checks" in case or not (multi or edit)
    grade = {"format": False, "exact": False if multi or edit else None,
             "structural": False if multi or edit else None,
             "functional": "incomplete" if relevant else None}
    if result["stop"] != "eos":
        return grade
    raw = result["text"]
    fence = FENCE.fullmatch(raw.strip())
    source = fence.group(1) if fence else raw
    expected = case["expected"]
    if multi:
        try:
            files = decode(source)
        except (ValueError, RecursionError):
            files = None
        if not isinstance(files, dict) or not all(isinstance(v, str) for v in files.values()):
            if relevant:
                grade["functional"] = "invalid_json"
            return grade
        grade["format"] = fence is None
        grade["exact"] = fence is None and files == expected
        if files.keys() != expected.keys():
            if relevant:
                grade["functional"] = "wrong_files"
            return grade
        grade["structural"] = all(tree(files[k]) == tree(expected[k]) for k in expected)
        if relevant:
            for path, check in case["checks"].items():
                outcome = behavior(files[path], check["name"], check["vectors"])
                grade["functional"] = outcome
                if outcome != "pass":
                    grade["file"] = path
                    break
    else:
        parsed = tree(source)
        grade["format"] = fence is None and parsed is not None
        if edit:
            grade["exact"] = raw.rstrip("\n") == expected.rstrip("\n")
            grade["structural"] = parsed == tree(expected)
        if relevant:
            check = case["checks"] if edit else {"name": case["entry"], "vectors": expected}
            grade["functional"] = behavior(source, check["name"], check["vectors"])
    return grade


def check_reference(case):
    """Check one authored development reference against all of its vectors."""
    source = case.get("reference", case["expected"])
    if isinstance(source, dict):
        source = json.dumps(source)
    grade = assess(case, {"stop": "eos", "text": source})
    if (grade["functional"] != "pass" or not grade["format"]
            or grade["exact"] is False or grade["structural"] is False):
        raise InfrastructureError(f"Reference failed for {case['id']}: {grade}")
