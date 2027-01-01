"""Paired, case-level experiment 002 decisions. No training or model imports."""
import ast
from collections import Counter
from decimal import Decimal

from plex_p7_functional import FENCE, assess
from plex_p7_report import summarize
from plex_p7_stage_002 import STEPS, number, require
from plex_p7_suite import decode

STANDARD = "standard"
PROBE = "file-map-v1"


def file_details(case, result):
    text = result["text"].strip()
    fence = FENCE.fullmatch(text)
    try:
        files = decode(fence.group(1) if fence else text)
    except (ValueError, RecursionError):
        files = None
    expected = case["expected"]
    if not isinstance(files, dict) or not all(isinstance(s, str) for s in files.values()):
        return {"file_set": False, "invalid_map": True}
    # Flag recognizable functions in the wrong file. Other semantic swaps need inspection.
    names = {check["name"]: path for path, check in case["checks"].items()}
    misplaced = []
    for path, src in files.items():
        try:
            for node in ast.parse(src).body:
                if isinstance(node, ast.FunctionDef) and node.name in names and names[node.name] != path:
                    misplaced.append([node.name, path])
        except (SyntaxError, ValueError, RecursionError):
            continue
    return dict(file_set=files.keys() == expected.keys(), invalid_map=False,
                missing=sorted(expected.keys() - files.keys()),
                extra=sorted(files.keys() - expected.keys()), misplaced=misplaced)


def grade_arm(cases, results, review=False):
    """The probe arm reuses exactly the standard non-map grades."""
    grades, summaries = {}, {}
    for profile in (STANDARD, PROBE):
        selected = [c for c in cases if profile == STANDARD or c["entry"] == "json"]
        outputs = results[profile]
        require(len(selected) == len(outputs), "Incomplete arm")
        group = []
        for case, result in zip(selected, outputs):
            grade = assess(case, result)
            require(grade["functional"] is not None, "Missing behavioral checks")
            if case["entry"] == "json":
                grade.update(file_details(case, result))
            grade["category"] = case["category"]
            grade["eos"] = result["stop"] == "eos"
            group.append(grade)
        summaries[profile] = summarize(selected, outputs, group)
        combined = dict(grades.get(STANDARD, {}))
        combined.update({c["id"]: g for c, g in zip(selected, group)})
        grades[profile] = combined
        summary = summaries[profile]
        summary["combined_passes"] = len(passes(combined))
        summary["file_errors"] = {key: sum(bool(g.get(key)) for g in group)
                                  for key in ("invalid_map", "missing", "extra", "misplaced")}
        if review:
            summary["by_file_count"] = {
                str(n): sum(combined[c["id"]]["functional"] == "pass" for c in cases
                            if c["entry"] == "json" and len(c["expected"]) == n) for n in (1, 2)}
            summary["by_family"] = {
                family: [c["id"] for c in cases[i:i+7] if combined[c["id"]]["functional"] == "pass"]
                for i, family in zip(range(0, 35, 7), ("timesheets", "groups", "votes", "rgb", "trees"))}
    return {"summary": summaries, "grades": grades}


def passes(grades):
    return {k for k, g in grades.items() if g["functional"] == "pass"}


def paired(base, candidate):
    require(base.keys() == candidate.keys(), "Unpaired grades")
    a, b = passes(base), passes(candidate)
    return dict(gained=sorted(b-a), lost=sorted(a-b),
                new_file_errors=sorted(k for k, g in base.items()
                                       if g.get("file_set") and not candidate[k]["file_set"]))


def counts(grades):
    return Counter(grades[k]["category"] for k in passes(grades))


def decision(base, history, review=None):
    """History contains verified (step, mean dev loss, standard grades) in order."""
    standard = base[STANDARD]
    maps = {k for k, g in standard.items() if g["category"] == "multifile"}
    controls = [standard, base[PROBE]]
    require(base[PROBE].keys() == standard.keys(), "Missing control cases")
    if review is not None:
        ok = all(g["eos"] for g in review.values())
        for control in controls:
            delta = paired(control, review)
            ok &= bool(delta["gained"] and not delta["lost"] and not delta["new_file_errors"])
        return {"action": "manual-inspection" if ok else "retain-base",
                "reason": "review passed numerical gates" if ok else "review gate failed"}

    def stop(action, reason, i):
        require(len(history) == i, "Stage after terminal decision")
        return dict(action=action, reason=reason)

    if (len(passes(standard)) + 2 > len(standard)
            or any(maps <= passes(control) for control in controls)):
        return stop("retain-base", "insufficient headroom", 0)
    best_total, best_maps = len(passes(standard)), len(maps & passes(standard))
    best_loss, stale = None, 0
    for i, (step, loss, grades) in enumerate(history, 1):
        require(i <= len(STEPS) and step == STEPS[i-1] and number(loss), "Invalid stage sequence")
        loss = Decimal(str(loss))
        actual = passes(grades)
        total, multi = len(actual), len(actual & maps)
        changes = [paired(control, grades) for control in controls]
        primary = changes[0]
        failures = []
        if any(not g["eos"] for g in grades.values()):
            failures.append("incomplete response")
        if len(primary["lost"]) >= 2:
            failures.append("two or more base losses")
        if maps.intersection(primary["lost"]):
            failures.append("lost base multi-file pass")
        if primary["new_file_errors"]:
            failures.append("new file-set failure")
        if best_loss is not None and loss > best_loss * Decimal("1.10"):
            failures.append("development loss rose over 10%")
        if failures:
            return stop("reject", ", ".join(failures), i)
        if (total >= len(passes(standard)) + 2 and total > len(passes(base[PROBE]))
                and counts(standard) <= counts(grades)
                and all(multi > len(maps & passes(c)) and not maps.intersection(d["lost"])
                        and not d["new_file_errors"] for c, d in zip(controls, changes))):
            return stop("review", "earliest eligible checkpoint", i)
        if (best_loss is None or total > best_total or multi > best_maps
                or (loss < best_loss and loss <= best_loss * Decimal("0.99"))):
            stale = 0
        else:
            stale += 1
        if stale >= 2 or step == STEPS[-1]:
            return stop("retain-base", "patience exhausted" if stale >= 2 else "step cap", i)
        best_total, best_maps = max(total, best_total), max(multi, best_maps)
        best_loss = loss if best_loss is None else min(loss, best_loss)
    return dict(action="stage", next_step=STEPS[len(history)], stale=stale)
