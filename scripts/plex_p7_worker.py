"""Persistent local P7 worker. JSONL protocol v1; no generated code execution."""
import argparse
import hashlib
from pathlib import Path
import json
import os
import sys
import threading
import time

MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
MAX_FRAME = 1024 * 1024


def validate_adapter(checkpoint):
    """Require a local training checkpoint with pinned provenance."""
    root = Path(checkpoint).expanduser().resolve(strict=True)
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    identity = state["identity"]
    step = state["step"]
    if identity.get("model") != MODEL or identity.get("revision") != REVISION:
        raise ValueError("Adapter base model or revision mismatch")
    if type(step) is not int or step <= 0:
        raise ValueError("Invalid checkpoint step")
    adapter = root / "adapter"
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if (config.get("base_model_name_or_path") != MODEL
            or config.get("revision") not in (None, REVISION)
            or config.get("peft_type") != "LORA"
            or config.get("task_type") != "CAUSAL_LM"
            or config.get("r") != identity.get("rank")):
        raise ValueError("Incompatible adapter configuration")
    weights = adapter / "adapter_model.safetensors"
    if not weights.is_file() or weights.stat().st_size == 0:
        raise ValueError("Missing adapter safetensors")
    if (adapter / "adapter_model.bin").exists():
        raise ValueError("Pickle adapter weights are not supported")
    from safetensors import safe_open
    # Decode only local safetensors; reject empty or unexpected tensor sets.
    with safe_open(str(weights), framework="pt", device="cpu") as tensors:
        keys = set(tensors.keys())
        if not keys or any(not key.endswith((".lora_A.weight", ".lora_B.weight"))
                           for key in keys):
            raise ValueError("Unexpected adapter tensor names")
        for key in keys:
            partner = (key.replace(".lora_A.weight", ".lora_B.weight")
                       if key.endswith(".lora_A.weight") else
                       key.replace(".lora_B.weight", ".lora_A.weight"))
            shape = tensors.get_slice(key).get_shape()
            if (partner not in keys or len(shape) != 2 or min(shape) <= 0
                    or shape[0 if key.endswith(".lora_A.weight") else 1] != config["r"]):
                raise ValueError("Invalid LoRA tensor pair or rank")
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return adapter, {"step": step, "revision": REVISION, "sha256": digest,
                     "checkpoint": str(root)}


class Engine:
    def __init__(self, checkpoint=None):
        self.adapter = None
        if checkpoint is not None:
            adapter_path, self.adapter = validate_adapter(checkpoint)
        started = time.perf_counter()
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable in P7 environment")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL, revision=REVISION, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, local_files_only=True,
            device_map={"": 0}, quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
        if self.adapter is not None:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(
                self.model, str(adapter_path), is_trainable=False, local_files_only=True)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.model.eval()
        self.load_seconds = time.perf_counter() - started

    def diagnostics(self):
        cuda = self.torch.cuda
        free, total = cuda.mem_get_info()
        return {"gpu": cuda.get_device_name(0), "free_bytes": free,
                "total_bytes": total, "allocated_bytes": cuda.memory_allocated(),
                "reserved_bytes": cuda.memory_reserved(), "load_seconds": self.load_seconds,
                "quantization": "NF4 double quant / BF16", "context_limit": 4096,
                "output_limit": 1024, "adapter": self.adapter}

    def generate(self, payload, cancelled, delta):
        from transformers import StoppingCriteria, StoppingCriteriaList, TextStreamer
        torch = self.torch
        messages = payload.get("messages")
        limit = payload.get("max_new_tokens", 512)
        if type(limit) is not int or not 1 <= limit <= 1024:
            raise ValueError("max_new_tokens must be 1..1024")
        if not isinstance(messages, list) or not messages or any(
            not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant")
            or not isinstance(m.get("content"), str) for m in messages):
            raise ValueError("Invalid messages")
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                    add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        count = inputs.input_ids.shape[1]
        if count + limit > 4096:
            raise ValueError("Context exceeds 4096 token budget")
        inputs = inputs.to("cuda")
        first = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()

        class Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return cancelled.is_set()

        class Stream(TextStreamer):
            def put(self, value):
                nonlocal first
                if not self.next_tokens_are_prompt and first is None:
                    first = time.perf_counter() - start
                super().put(value)

            def on_finalized_text(self, text, stream_end=False):
                if text:
                    delta(text)

        streamer = Stream(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=limit, do_sample=False,
                streamer=streamer, stopping_criteria=StoppingCriteriaList([Stop()]))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        tokens = output[0][count:]
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        reason = "cancelled" if cancelled.is_set() else (
            "eos" if len(tokens) and tokens[-1].item() in eos else
            "length" if len(tokens) >= limit else "other")
        return {"text": self.tokenizer.decode(tokens, skip_special_tokens=True),
                "model": MODEL, "revision": REVISION, "adapter": self.adapter, "stop": reason,
                "input_tokens": count, "generated_tokens": len(tokens),
                "elapsed_seconds": elapsed, "first_token_seconds": first,
                "tokens_per_second": len(tokens) / max(elapsed, 1e-9),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def serve(reader, writer, factory=Engine):
    lock = threading.Lock()
    active = None
    idle = threading.Event()
    idle.set()
    seen = set()

    def emit(id_, kind, payload):
        with lock:
            writer.write(json.dumps({"version": 1, "id": id_, "type": kind,
                                     "payload": payload}, ensure_ascii=True) + "\n")
            writer.flush()

    try:
        engine = factory()
    except Exception as exc:
        emit(None, "error", {"code": "load_failed", "message": str(exc)})
        return 1
    emit(None, "ready", {"model": MODEL, "revision": REVISION, "adapter": getattr(engine, "adapter", None)})
    def run(id_, payload, stop):
        try:
            emit(id_, "started", {})
            result = engine.generate(payload, stop, lambda text: emit(id_, "delta", {"text": text}))
            idle.set()
            emit(id_, "cancelled" if stop.is_set() else "result", result)
        except Exception as exc:
            idle.set()
            emit(id_, "error", {"code": "generation_failed", "message": str(exc)})

    try:
        while True:
            raw = reader.readline(MAX_FRAME + 1)
            if not raw:
                break
            if len(raw) > MAX_FRAME:
                emit(None, "error", {"code": "frame_too_large"})
                break
            id_ = None
            try:
                req = json.loads(raw)
                if not isinstance(req, dict):
                    raise ValueError("Expected object")
                id_ = req.get("id")
                if not isinstance(id_, str) or not id_ or len(id_) > 128:
                    raise ValueError("Invalid id")
                if req.get("version") != 1 or id_ in seen:
                    raise ValueError("Invalid version or duplicate id")
                if len(seen) >= 100000:
                    raise ValueError("Session request limit reached")
                seen.add(id_)
                kind = req.get("type")
                payload = req.get("payload", {})
                if not isinstance(payload, dict):
                    raise ValueError("Invalid payload")
                busy = not idle.is_set()
                if kind == "health":
                    emit(id_, "result", {"state": "generating" if busy else "ready",
                                         "model": MODEL, "revision": REVISION, "adapter": getattr(engine, "adapter", None)})
                elif kind == "diagnostics":
                    if busy:
                        emit(id_, "error", {"code": "busy"})
                    else:
                        emit(id_, "result", engine.diagnostics() if hasattr(engine, "diagnostics") else {})
                elif kind == "generate":
                    if busy:
                        emit(id_, "error", {"code": "busy"})
                        continue
                    if active is not None:
                        active[2].join()
                    idle.clear()
                    stop = threading.Event()
                    thread = threading.Thread(target=run, args=(id_, payload, stop))
                    active = (id_, stop, thread)
                    thread.start()
                elif kind == "cancel":
                    matched = busy and payload.get("target_id") == active[0]
                    if matched:
                        active[1].set()
                    emit(id_, "result", {"cancel_requested": bool(matched)})
                elif kind == "shutdown":
                    if busy:
                        active[1].set()
                        active[2].join()
                    emit(id_, "result", {"state": "stopping"})
                    break
                else:
                    raise ValueError("Unknown request type")
            except (ValueError, TypeError) as exc:
                emit(id_, "error", {"code": "invalid_request", "message": str(exc)})
    finally:
        if active is not None:
            active[1].set()
            active[2].join()
    return 0


if __name__ == "__main__":
    # Keep library and native stdout chatter away from the protocol pipe.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-checkpoint")
    args = parser.parse_args()
    sys.exit(serve(sys.stdin, protocol, lambda: Engine(args.adapter_checkpoint)))
