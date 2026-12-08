"""M12 safety contract only: token alignment and bounded schedule, no worker.

A future worker must independently enforce these invariants on actual admitted
bytes and exact owner approval. This module cannot load a model or train.
"""
import hashlib
import json
import random

IGNORE = -100
EOS = 3
BUDGETS = {"M12-B": 8, "M12-C": 50}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def packed_copy(prompt, answer, fitted_vocab):
    require(type(fitted_vocab) is int and 260 <= fitted_vocab <= 32768,
            "Invalid fitted vocabulary")
    require(type(prompt) is list and type(answer) is list and prompt and answer,
            "Nonempty prompt and answer required")
    require(all(type(token) is int and 4 <= token < fitted_vocab
                for token in prompt + answer), "Control or out-of-range token")
    require(len(answer) + 1 <= 96 and len(prompt) + len(answer) + 1 <= 1024,
            "Frozen context or generation budget exceeded")
    return {"inputIds": prompt + answer,
            "targetIds": [IGNORE] * (len(prompt) - 1) + answer + [EOS],
            "supervisedPositions": len(answer) + 1}


def review_schedule(stage, train, development_ids, seed, maximum_target_tokens):
    """Preview distinct train-only batch-one updates; no authorization."""
    require(stage in BUDGETS and type(seed) is int and 0 <= seed < 2**32,
            "Unsupported stage or seed")
    require(type(maximum_target_tokens) is int and maximum_target_tokens > 0,
            "Explicit positive supervised-token budget required")
    require(type(train) is dict and len(train) == 256 and
            type(development_ids) is list and len(development_ids) == 64
            and all(type(key) is str and key for key in list(train) + development_ids)
            and len(set(development_ids)) == 64 and set(train).isdisjoint(development_ids),
            "Frozen split counts or split isolation violated")
    require(all(type(n) is int and 2 <= n <= 96 for n in train.values()),
            "Target counts must include nonempty content and EOS")
    ids = sorted(train)
    random.Random(seed).shuffle(ids)
    steps = [{"update": i + 1, "recordId": key, "supervisedPositions": train[key]}
             for i, key in enumerate(ids[:BUDGETS[stage]])]
    total = sum(step["supervisedPositions"] for step in steps)
    require(total <= maximum_target_tokens, "Supervised-token budget exceeded")
    payload = json.dumps(steps, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"stage": stage, "seed": seed, "schedule": steps,
            "scheduleSha256": hashlib.sha256(payload).hexdigest(),
            "supervisedPositions": total, "maximumTargetTokens": maximum_target_tokens,
            "batchSize": 1, "gradientAccumulationSteps": 1,
            "maximumOptimizerUpdates": BUDGETS[stage], "trainingAuthorized": False,
            "optimizerUpdatesCompleted": 0, "workerImplemented": False,
            "finalHoldoutAccessed": False}
