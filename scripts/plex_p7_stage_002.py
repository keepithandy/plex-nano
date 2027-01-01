"""Experiment 002 stage evidence. Never deserialize optimizer state during evaluation."""
import hashlib
import math
from pathlib import Path
from statistics import mean

from plex_p7_suite import ROOT, decode
from plex_p7_worker import MODEL, REVISION, validate_adapter

STEPS = (1, 2, 4, 8, 12, 16)
TRAIN_SHA = "6d1a0e71b0ed8afd9860d2dc296ba11377ddb0dcf21456df3102a890c7d07310"
REVIEW_SHA = "347ed5a0faeb5fcac6fe2bb0c476a62143bd03e3492372fd91442f18294a1bda"
IDENTITY = dict(model=MODEL, revision=REVISION, dataset_sha256=TRAIN_SHA, seed=42,
                rank=16, context=1024, accumulation=16, lr=1e-4)
WEIGHTS = "adapter/adapter_model.safetensors"
CONFIG = "adapter/adapter_config.json"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def snapshot(path):
    files = {}
    for name in ("state.json", "optimizer.pt", WEIGHTS, CONFIG):
        require((path / name).stat().st_size > 0, "Empty checkpoint component")
        files[name] = digest(path / name)
    return files


def trainer_hash():
    return digest(ROOT / "scripts/plex_p7_train.py")


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def inspect_stage(path, step, parent):
    path = Path(path).resolve(strict=True)
    require(step in STEPS and path.name == f"checkpoint-{step:04d}", "Wrong stage directory")
    files = snapshot(path)
    _, adapter = validate_adapter(path)
    state = decode((path / "state.json").read_bytes())
    config = decode((path / CONFIG).read_bytes())
    report_path = path.parent / "report.json"
    report = decode(report_path.read_bytes())
    require(adapter["sha256"] == files[WEIGHTS] and adapter["step"] == step
            and state["identity"] == IDENTITY and state["step"] == step
            and all(report[k] == v for k, v in IDENTITY.items()), "Wrong experiment identity")
    require(config["lora_alpha"] == 32 and config["lora_dropout"] == 0.05
            and config["bias"] == "none" and not config.get("use_dora")
            and not config.get("use_rslora") and not config.get("modules_to_save")
            and sorted(config["target_modules"]) == sorted(
                f"{p}_proj" for p in ("q", "k", "v", "o", "gate", "up", "down")),
            "Unexpected adapter configuration")
    receipt = report["experiment_002"]
    require(receipt == dict(trainer=trainer_hash(), checkpoint=files,
                            parent=parent["files"] if parent else None),
            "Missing or changed checkpoint, trainer or resume parent")
    # PEFT serializes its target-module set in process-dependent order.
    config["target_modules"] = sorted(config["target_modules"])
    require(all(digest(path.parent / k) == files[k] for k in (WEIGHTS, CONFIG)),
            "Reloaded adapter differs from numbered checkpoint")
    metrics = state["metrics"]
    params = state["parameters"]
    require(isinstance(params, list) and params and len(set(params)) == len(params)
            and all("lora_" in name for name in params), "Invalid trainable parameter list")
    require(len(metrics) == step and metrics == report["metrics"]
            and report["train_tokens"] == 48449, "Incomplete stage history")
    if parent:
        require(step != 1 and parent["adapter"]["step"] == STEPS[STEPS.index(step)-1]
                and metrics[:len(parent["metrics"])] == parent["metrics"]
                and params == parent["parameters"] and config == parent["config"],
                "Resume history or configuration drift")
    else:
        require(step == 1, "Missing parent checkpoint")
    for i, row in enumerate(metrics, 1):
        require(type(row["step"]) is int and row["step"] == i and number(row["loss"])
                and number(row["gradient_norm"]) and row["gradient_norm"] > 0
                and ("validation_loss" in row) == (i in STEPS), "Invalid optimizer history")
        if i in STEPS:
            losses = row["validation_loss"]
            require(isinstance(losses, list) and len(losses) == 35 and all(map(number, losses)),
                    "Expected 35 finite development losses")
    dev = metrics[-1]["validation_loss"]
    require(report["validation_loss"] == dev and number(report["reload_loss"])
            and abs(report["reload_loss"] - dev[0]) <= 0.05, "Invalid reload evidence")
    return dict(adapter=adapter, files=files, config=config, report_sha256=digest(report_path),
                parameters=params, metrics=metrics, dev_loss=mean(dev))
