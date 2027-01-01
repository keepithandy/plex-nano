"""Offline QLoRA smoke; never overwrite foundation or existing runs."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

from plex_p7_suite import decode, normalized_prompt, reject_evaluation_overlap

MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
DATA = Path(__file__).resolve().parents[1] / "training/p7/seed.json"


def load_rows(path):
    return validated_rows(path.read_bytes())


def validated_rows(raw):
    rows = decode(raw)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Expected a list of training records")
    ids, prompts, families = set(), set(), {}
    for row in rows:
        for key in ("id", "split", "family", "prompt", "answer", "provenance"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError("Invalid field: " + key)
        prompt = normalized_prompt(row["prompt"])
        if row["split"] not in ("train", "dev") or row["id"] in ids or prompt in prompts:
            raise ValueError("Invalid split or duplicate example")
        ids.add(row["id"])
        prompts.add(prompt)
        if families.setdefault(row["family"], row["split"]) != row["split"]:
            raise ValueError("Family leakage")
    if set(families.values()) != {"train", "dev"}:
        raise ValueError("Both splits required")
    reject_evaluation_overlap(rows)
    return rows


def encode(tokenizer, row, limit=1024):
    messages = [{"role": "user", "content": row["prompt"]}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": row["answer"]}], tokenize=False)
    p = tokenizer.encode(prefix, add_special_tokens=False)
    ids = tokenizer.encode(full, add_special_tokens=False)
    if ids[:len(p)] != p or len(ids) <= len(p) or len(ids) > limit:
        raise ValueError("Template boundary or context violation: " + row["id"])
    return ids, [-100] * len(p) + ids[len(p):]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check-data", action="store_true",
                      help="Validate rows and screen for benchmark overlap, then exit before loading ML libraries")
    parser.add_argument("--steps", type=int, choices=range(1, 101), default=1)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--resume", type=Path, help="Trusted local checkpoint only")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    args = parser.parse_args()
    raw = args.dataset.read_bytes()
    rows = validated_rows(raw)
    digest = hashlib.sha256(raw).hexdigest()
    if args.check_data:
        if args.resume:
            parser.error("--check-data cannot resume a run")
        print(json.dumps({"dataset_sha256": digest,
                          "train": sum(r["split"] == "train" for r in rows),
                          "dev": sum(r["split"] == "dev" for r in rows),
                          "public_suite_overlap_detected": False,
                          "training_performed": False}))
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    set_seed(42)
    if args.checkpoint_every < 1:
        parser.error("checkpoint interval must be positive")
    identity = {"model": MODEL, "revision": REVISION, "dataset_sha256": digest,
                "seed": 42, "rank": 16, "context": 1024, "accumulation": 16, "lr": 1e-4}
    from plex_p7_stage_002 import TRAIN_SHA, snapshot, trainer_hash
    receipt = None
    if digest == TRAIN_SHA:
        receipt = dict(trainer=trainer_hash(), parent=snapshot(args.resume) if args.resume else None)
    previous = None
    if args.resume:
        previous = json.loads((args.resume / "state.json").read_text())
        if previous["identity"] != identity or not 0 < previous["step"] < args.steps:
            raise ValueError("Checkpoint identity or target step mismatch")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    train = [encode(tok, r) for r in rows if r["split"] == "train"]
    dev = [encode(tok, r) for r in rows if r["split"] == "dev"]
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
        dtype=torch.bfloat16)
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM", bias="none"))
    if previous:
        base = model.unload()
        model = PeftModel.from_pretrained(base, args.resume / "adapter", is_trainable=True)
    params = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    if not params or any("lora_" not in n for n,p in params):
        raise RuntimeError("Unexpected trainable parameters")
    optimizer = torch.optim.AdamW([p for n,p in params], lr=1e-4)
    def loss_for(pair):
        ids, labels = pair
        x = torch.tensor([ids], device="cuda")
        y = torch.tensor([labels], device="cuda")
        return model(input_ids=x, attention_mask=torch.ones_like(x), labels=y).loss
    metrics = []
    first_step = 0
    if previous:
        if previous["parameters"] != [n for n,p in params]:
            raise ValueError("Checkpoint parameter order mismatch")
        state = torch.load(args.resume / "optimizer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        first_step = previous["step"]
        metrics = previous["metrics"]
    def validate():
        model.eval()
        with torch.no_grad():
            values = [loss_for(pair).item() for pair in dev]
        if not all(map(math.isfinite, values)):
            raise RuntimeError("Nonfinite validation")
        model.train()
        return values
    def checkpoint(step):
        target = args.output / f"checkpoint-{step:04d}"
        temporary = args.output / f".checkpoint-{step:04d}.partial"
        temporary.mkdir()
        model.save_pretrained(temporary / "adapter", safe_serialization=True)
        torch.save({"optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all()}, temporary / "optimizer.pt")
        (temporary / "state.json").write_text(json.dumps({"identity": identity, "step": step,
            "parameters": [n for n,p in params], "metrics": metrics}, indent=2))
        temporary.rename(target)
        print("Checkpoint:", target, flush=True)
    model.train()
    for step in range(first_step, args.steps):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        rng = random.Random(42 + step)
        for i in range(16):
            loss = loss_for(train[rng.randrange(len(train))])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            losses.append(loss.item())
            (loss / 16).backward()
        norm = torch.nn.utils.clip_grad_norm_([p for n,p in params], 1.0, error_if_nonfinite=True).item()
        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError("Invalid adapter gradient")
        optimizer.step()
        record = {"step": step + 1, "loss": sum(losses)/len(losses), "gradient_norm": norm}
        if (step + 1) % args.checkpoint_every == 0 or step + 1 == args.steps:
            record["validation_loss"] = validate()
        metrics.append(record)
        print(record, flush=True)
        if "validation_loss" in record:
            checkpoint(step + 1)
    model.eval()
    with torch.no_grad():
        validation = [loss_for(pair).item() for pair in dev]
    if not all(map(math.isfinite, validation)):
        raise RuntimeError("Nonfinite validation")
    adapter = args.output / "adapter"
    model.save_pretrained(adapter, safe_serialization=True)
    tok.save_pretrained(adapter)
    # Unload without merging, then reload adapter on the same frozen base.
    base = model.unload()
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
    model.eval()
    with torch.no_grad():
        reload_loss = loss_for(dev[0]).item()
    if not math.isfinite(reload_loss) or abs(reload_loss - validation[0]) > 0.05:
        raise RuntimeError("Adapter reload mismatch")
    report = {"model": MODEL, "revision": REVISION, "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "seed": 42, "rank": 16, "context": 1024, "accumulation": 16, "lr": 1e-4,
        "trainable_parameters": sum(p.numel() for n,p in params), "train_tokens": sum(len(x[0]) for x in train),
        "metrics": metrics, "validation_loss": validation, "reload_loss": reload_loss,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "seconds": time.monotonic()-start}
    if receipt is not None:
        receipt["checkpoint"] = snapshot(args.output / f"checkpoint-{args.steps:04d}")
        report["experiment_002"] = receipt
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
