# Plex 7B — Dashboard Migration Roadmap

Status: proposed for owner review; documentation only. Companion to P7-01 in draft PR #239. Preserve the scratch-model master roadmap and research.

## Starting evidence

Existing README identifies scripts/PlexLocal.py as the local terminal dashboard, launched via plex, npm start or Python. It supports deterministic JavaScript edits, buffer review, diff, undo and save-as, with separate M11 inference in WSL. Do not credit deterministic edits to the model.

Owner-reported local smoke test: RTX 4080 SUPER, Python 3.12.16, PyTorch 2.11.0+cu128, Transformers 5.27.1, bitsandbytes 0.51.0. Qwen/Qwen2.5-Coder-7B-Instruct revision c03e6d358207e414f1eca0bb1891e29f1db0e242, NF4 double quantization, BF16 compute, greedy decoding. Generated 341 tokens in 9.36 s (36.44 tokens/s), peak allocated/reserved 5.30/5.36 GiB. Missing C compiler resolved by build-essential; nonfatal POSIX macro warnings remained. Function correct by inspection, but redundant dictionary and one incorrect expected test output (g, not d). No generated code executed. Single cold smoke test, not a formal benchmark or training result.

## P7-DASH-01 — Architecture audit and migration contract
- 01.1 Inventory Python dashboard, npm/CLI launchers, packaging and tests; pin audited revision.
- 01.2 Trace legacy inference, editor commands, state and WSL boundaries.
- 01.3 Define backend interface, model registry and explicit legacy mode; preserve existing workflows.
- 01.4 Define Windows-to-WSL startup, configuration, local-only transport, lifecycle and error contracts.
- Gate: documented file-level implementation plan, compatibility risks and regression matrix. No model changes.

## P7-DASH-02 — Working 7B dashboard
- 02.1 Implement persistent WSL worker in isolated .venv-p7, load pinned candidate once, validate CUDA and cache.
- 02.2 Connect existing terminal dashboard via structured IPC; request IDs, health, timeout, cancellation, clean shutdown; no network listener by default.
- 02.3 Add streaming chat, bounded context, native chat template, clear/reset, configurable generation and explicit model identity.
- 02.4 Connect supplied code and proposed edits; preview diff, explicit acceptance, undo and save-as. Never auto-execute generated code or overwrite originals.
- 02.5 Preserve deterministic commands and label their output separately; legacy 600M remains opt-in.
- 02.6 Windows launch and recovery: one PowerShell command, actionable missing-dependency messages, no automatic model downloads or training.
- Gate: owner can launch, send two consecutive requests without reloading weights, cancel a generation, review an edit and exit cleanly. Verify legacy editor regression tests.

## P7-DASH-03 — Performance and research controls
- 03.1 Display model revision, quantization, context usage, GPU memory, time to first token, generation throughput and errors; distinguish cold/warm measurements.
- 03.2 Model Lab: candidate selection and explicit load/unload; only one GPU model resident by default.
- 03.3 Integrate P7-01 benchmark runner/results when available; raw model vs deterministic editor metrics separated; show pending data honestly.
- 03.4 Research Archive links Nano and 600M evidence; training controls remain disabled until separately approved training plan and memory validation.
- 03.5 Packaging, CPU/mock tests, Windows/WSL owner acceptance and rollback instructions.
- Gate: reproducible launch, benchmark provenance, no silent fallback, no regression to legacy editing, owner sign-off.

## Boundaries and sequencing

P7-DASH-01 can proceed alongside P7-01 benchmark infrastructure. P7-DASH-02 may use Qwen as a provisional candidate without selecting the final foundation. P7-DASH-03 benchmark integration depends on P7-01 runner/results. No fine-tuning, final model selection, master roadmap replacement, merge or release is authorized by this document. Retain upstream attribution and license; label the model as Plex 7B development foundation powered by Qwen until specialization is demonstrated. Do not commit weights, local caches, secrets or private code. No GUI/web rewrite assumed: retain terminal dashboard unless owner approves a different interface.

Next approval keyword: `P7-DASH-01 — Architecture Audit & Migration Contract`.
