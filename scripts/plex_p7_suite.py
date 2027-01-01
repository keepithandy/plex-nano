"""Frozen, public Plex 7B development inputs and experiment 001 identities."""
import ast
import hashlib
import json
from pathlib import Path

from plex_p7_benchmark import DATA, ROOT

DEVELOPMENT = ROOT / "benchmarks/p7/development-001.json"
DEVELOPMENT_SHA = "a945568ec52d704ba69f0b939344b748f283f1014f89bef59daf00277a3187da"
PILOT_SHA = "aafc236d5e8be5d93ec42ac404496d8963d048e60a5df42b6dc55b501363c814"
TRAINING_SHA = "67a18bfa6e995017a9d40c37c2f75a694b4b47210c8126ab733990f88aec353e"

# These five steps were chosen before comparative evaluation in PR #239.
# Weight digests come from the resident smoke receipt in the execution ledger.
WEIGHTS = {
    10: "da3b06a3945746a59a276a80a79fa54b2a1e0fbe100a8ba14a607d035e66c11e",
    30: "b8268e5aa362e380ef1107baf6eb08bf3fc2a7d9c1007ef5de4a21c46490803f",
    50: "c64409f59ddbd21cf2f29fecea405edeb67832f68d2a611d006df37af3f6bb90",
    90: "c51308e3affbec3bc1dfb039a87a1ec529cd832e194fa5e4b6d3d02f8d513cb6",
    100: "309beb9ca1b2c398d070ce35727481b7f697aaed3928a3e8d12818f182b19c9f",
}
CONFIG_SHA = "aae627a7a60cfc4f66ff4432082fdd833dabb6e9243ecf7a608918498299286f"


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Duplicate JSON key")
        obj[key] = value
    return obj


def reject_constant(_):
    raise ValueError("Invalid JSON constant")


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)


def checked_bytes(path, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Digest mismatch for {Path(path).name}")
    return raw


def check_checkpoint(adapter, identity):
    """Bind an already validated checkpoint to the first recorded experiment."""
    step = identity["step"]
    if step not in WEIGHTS or identity["sha256"] != WEIGHTS[step]:
        raise ValueError("Unexpected experiment 001 adapter digest")
    checked_bytes(adapter / "adapter_config.json", CONFIG_SHA)
    state = decode((adapter.parent / "state.json").read_bytes())
    if state["identity"]["dataset_sha256"] != TRAINING_SHA:
        raise ValueError("Unexpected experiment 001 training data")


def normalized_prompt(prompt):
    return " ".join(prompt.casefold().split())


def source_keys(answer):
    """Compare Python syntax, including individual source files inside JSON."""
    if isinstance(answer, str):
        try:
            obj = decode(answer)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            answer = obj
    sources = answer.values() if isinstance(answer, dict) else (answer,)
    for source in sources:
        if not isinstance(source, str):
            continue
        try:
            yield ast.dump(ast.parse(source.strip()), include_attributes=False)
        except (SyntaxError, ValueError, RecursionError):
            continue


def reject_evaluation_overlap(rows):
    """A deterministic guard against copying, not a semantic independence test."""
    protected = decode(checked_bytes(DATA, PILOT_SHA)) + decode(
        checked_bytes(DEVELOPMENT, DEVELOPMENT_SHA))
    prompts = {normalized_prompt(case["prompt"]) for case in protected}
    answers = {key for case in protected
               for key in source_keys(case.get("reference", case["expected"]))}
    for row in rows:
        if normalized_prompt(row["prompt"]) in prompts:
            raise ValueError("Evaluation prompt overlap: " + row["id"])
        if not answers.isdisjoint(source_keys(row["answer"])):
            raise ValueError("Evaluation source overlap: " + row["id"])
