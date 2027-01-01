"""Build or verify the offline P7 experiment 002 candidate. Never starts training."""
import argparse
import ast
import builtins
from collections import Counter
import hashlib
import json

from plex_p7_functional import behavior, check_reference
from plex_p7_suite import (DATA, DEVELOPMENT, ROOT, decode, normalized_prompt,
                           reject_evaluation_overlap)
from plex_p7_tasks_002 import DEV, REVIEW, TRAIN
from plex_p7_train import MODEL, REVISION, encode, validated_rows

DATASET = ROOT / "training/p7/expanded-002.json"
REVIEW_SET = ROOT / "benchmarks/p7/review-002.json"
ORIGIN = "Original synthetic Python by Codex for Plex 7B experiment 002. See scripts/plex_p7_tasks_002.py."
SOURCE = " Return complete Python source only. Do not mutate inputs."
MAPS = (
    "Reply with one JSON object. Use the changed filenames as keys and their complete Python source strings as values. Omit unmodified files.",
    "Give me only a JSON map of edits, keyed by filename. Include full Python text for each modified file and nothing for other files.",
    "Send back just the files you edited as JSON, with one filename per key and its entire Python source as a string.",
)
FILES = ("live.py", "preview.py", "export.py", "local.py", "archive.py", "report.py")


def function(signature, expression, layout):
    name = signature.split("(")[0]
    bodies = [
        f"    return {expression}",
        f"    result = {expression}\n    return result",
        f"    # {name} is part of the public API\n    return {expression}",
        f"    value = {expression}\n    return value",
    ]
    return f"def {signature}:\n{bodies[layout]}\n"


def example(task, layout, batch=False):
    sig, goal, bad, good, vectors = task
    name, args = sig[:-1].split("(")
    if batch:
        name += "_batch"
        sig = name + "(batch)"
        target = args if "," in args else args + ","
        bad, good = [f"[{expr} for {target} in batch]" for expr in (bad, good)]
        goal = f"Return a list in batch order. Apply this rule to each argument list ({args}): {goal}"
        inputs, outputs = map(list, zip(*vectors))
        vectors = [([inputs], outputs), ([[]], []), ([inputs[::-1]], outputs[::-1])]
    return (goal, function(sig, bad, layout), function(sig, good, layout),
            {"name": name, "vectors": vectors})


def file_case(tasks, index, pair):
    # Vary both position and number of unrelated files independently of the edit.
    seed = f"{tasks[index][0]}-{pair}"
    def order(label):
        return hashlib.sha256((seed + label).encode()).digest()

    filenames = sorted(FILES, key=order)[:2 + index % 3]
    targets = sorted(filenames, key=lambda path: order("edit-" + path))
    # Every operation has one batch and one scalar file-map appearance.
    batch = bool((index // 2) % 2) == pair
    files, changes, checks, requests = {}, {}, {}, []
    for j in range(2 if pair else 1):
        path = targets[j]
        goal, before, after, check = example(tasks[index+j], order(path)[0] % 4, batch)
        files[path], changes[path], checks[path] = before, after, check
        requests.append(f"{path}: {goal}")
    for j, path in enumerate(targets[len(changes):]):
        # Include the sibling operation as a distractor for single-file edits.
        other = index ^ 1 if not pair and not j else (index+j+2) % len(tasks)
        files[path] = example(tasks[other], order(path)[0] % 4, batch)[1]
    header = ("Fix only the modules named below.", "Apply these Python changes only.",
              "Limit the patch to the listed requests.")[index % 3]
    prompt = "\n".join([header, *requests, "Keep unrelated text and final newlines intact. " + MAPS[(index//3) % 3]])
    if tasks is REVIEW:
        prompt = "\n".join(["Please correct these functions.", *requests,
                            "Preserve the rest verbatim. Respond in JSON only: changed filename to full source including trailing newline."])
    if (index // 4) % 2:
        context = json.dumps({p: files[p] for p in filenames})
    else:
        context = "\n".join(f"{p}:\n{files[p]}" for p in filenames)
    return dict(category="multifile", entry="json", prompt=prompt + "\n\n" + context,
                expected=changes, checks=checks), {p: files[p] for p in changes}


def cases(tasks):
    for i, task in enumerate(tasks):
        sig, goal, _, _, vectors = task
        name = sig.split("(")[0]
        request = ("Implement", "Write a Python function named", "I need", "Define")[i % 4]
        yield name, "gen", dict(category="generation", entry=name,
                                prompt=f"{request} {sig}. {goal}{SOURCE}",
                                reference=example(task, 0)[2], expected=vectors), {}
        _, before, after, check = example(task, 1)
        if i % 2:
            request = f"{goal} Edit only the expression assigned to result. Preserve all other characters."
            case = dict(category="edit", entry="exact", expected=after, checks=check)
        else:
            request = f"Repair {name} without changing its signature. {goal}"
            case = dict(category="bugfix", entry=name, reference=after, expected=vectors)
        case["prompt"] = request + SOURCE + "\n" + before
        yield name, "edit" if i % 2 else "fix", case, {"source": before}
        yield name, "one", *file_case(tasks, i, False)
        if i % 2 == 0:
            yield name, "two", *file_case(tasks, i, True)


def answer(case):
    return (json.dumps(case["expected"]) if case["entry"] == "json"
            else case.get("reference", case["expected"]))


def fingerprints(source):
    """Ignore function/variable names and unwrap local assignments in return expressions."""
    tree = ast.parse(source)
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        names = {a.arg: f"arg{i}" for i, a in enumerate(fn.args.args)}
        for node in ast.walk(fn):
            if isinstance(node, ast.Name) and node.id not in vars(builtins):
                node.id = names.setdefault(node.id, f"local{len(names)}")
        for node in ast.walk(fn):
            if isinstance(node, (ast.Return, ast.Assign)) and node.value and not isinstance(node.value, ast.Name):
                yield ast.dump(node.value)


def verify_behavior(case, originals):
    check_reference(case)
    for path, before in originals.items():
        if case["entry"] == "json":
            check = case["checks"][path]
        elif case["entry"] == "exact":
            check = case["checks"]
        else:
            check = {"name": case["entry"], "vectors": case["expected"]}
        status = behavior(before, check["name"], check["vectors"])
        if not status.startswith("wrong_answer@"):
            raise ValueError(f"{case['id']} {path} defect not demonstrated: {status}")


def build(judge=False):
    seen, prompts, answers, families = {}, set(), set(), set()
    rows, review, counts = [], [], Counter()
    for suite in (DATA, DEVELOPMENT):
        for case in decode(suite.read_bytes()):
            ref = case.get("reference", case["expected"])
            for src in ref.values() if isinstance(ref, dict) else [ref]:
                if isinstance(src, str):
                    for key in fingerprints(src):
                        seen[key] = "public"
    for split, tasks in (("train", TRAIN), ("dev", DEV), ("review", REVIEW)):
        names = {task[0].split("(")[0] for task in tasks}
        if families & names or len(names) != len(tasks) or len(tasks) % 2:
            raise ValueError("Duplicate family or incomplete pair")
        families.update(names)
        family = {}
        for i in range(0, len(tasks), 2):
            pair = [t[0].split("(")[0] for t in tasks[i:i+2]]
            family.update(dict.fromkeys(pair, "+".join(pair)))
        for name, style, case, originals in cases(tasks):
            case["id"] = f"p7-002-{name}-{style}"
            prompt, target = normalized_prompt(case["prompt"]), answer(case)
            if prompt in prompts or target in answers:
                raise ValueError(f"Duplicate prompt or answer: {case['id']}")
            prompts.add(prompt)
            answers.add(target)
            sources = decode(target) if case["entry"] == "json" else {"source": target}
            if originals and sources.keys() != originals.keys():
                raise ValueError("File set mismatch")
            for path, src in sources.items():
                if not src.endswith("\n") or src == originals.get(path):
                    raise ValueError(f"Invalid edit: {case['id']}")
                for key in fingerprints(src):
                    if seen.setdefault(key, split) != split:
                        raise ValueError(f"Cross-split expression: {case['id']} vs {seen[key]}: {key}")
            if judge:
                verify_behavior(case, originals)
            counts[split, style] += 1
            if split == "review":
                review.append(case)
            else:
                rows.append(dict(id=case["id"], family=family[name],
                                 split=split, prompt=case["prompt"], answer=target, provenance=ORIGIN))
    reject_evaluation_overlap([dict(id=c["id"], prompt=c["prompt"], answer=answer(c)) for c in review])
    validated_rows(serialize(rows))
    return rows, review, counts


def serialize(data):
    return (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create missing outputs, never overwrite")
    parser.add_argument("--judge", action="store_true", help="Use the existing Linux isolated judge")
    parser.add_argument("--tokens", action="store_true", help="Check local tokenizer only, no model")
    args = parser.parse_args()
    rows, review, counts = build(args.judge)
    if args.tokens:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
        for split in ("train", "dev", "review"):
            group = ([dict(prompt=c["prompt"], answer=answer(c)) for c in review]
                     if split == "review" else [r for r in rows if r["split"] == split])
            lengths = [len(encode(tok, row)[0]) for row in group]
            print(split, "tokens", sum(lengths), "min", min(lengths), "max", max(lengths))
    for path, data in ((DATASET, rows), (REVIEW_SET, review)):
        raw = serialize(data)
        if args.write and not path.exists():
            with path.open("xb") as out:
                out.write(raw)
        if path.read_bytes() != raw:
            raise ValueError(f"Rebuild mismatch for {path}")
        print(path.name, len(data), hashlib.sha256(raw).hexdigest())
    print(counts, "judge", args.judge, "tokens", args.tokens)


if __name__ == "__main__":
    main()
