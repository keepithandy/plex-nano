# Plex 7B — execution ledger and continuation contract

## Mission and boundaries
Build one specialized local coding model, using an existing open-weight foundation and adapter training rather than restarting scratch pretraining. Preserve the original 27.6M and 600.4M research, checkpoints, legacy CLI and master roadmap. Qwen2.5-Coder-7B-Instruct is the working experimental foundation, not a proven winner of the candidate comparison. Owner has requested restarting training; experimental adaptation is authorized, production promotion and merge are not. Keep this PR draft on its existing branch. No automatic repository discovery, code execution from chat, file overwrites or training on benchmark answers.

## Evidence ledger
Status terms: committed = source exists in branch; verified = owner reported actual local output; pending = not implemented or not verified. Never infer completion from an approval or a plan.

| Work | Evidence | Status |
|---|---|---|
| P7-01 initial foundation survey | docs/PLEX-P7-01-FOUNDATION-RESEARCH.md, 005a0c6 | committed; candidate claims need primary-source/license verification |
| Dashboard roadmap | docs/PLEX-P7-DASHBOARD-ROADMAP.md, 5cb183e | committed |
| Architecture audit | docs/PLEX-P7-DASH-01-ARCHITECTURE-AUDIT.md, 5736200 | committed |
| Persistent inference | scripts/plex_p7_worker.py, 540df2b | verified locally |
| Private JSONL client | scripts/plex_p7_client.py, aff0a44 | verified locally |
| Chat/history | scripts/plex_p7_chat.py, 918dec3 | verified locally |
| Workspace | scripts/plex_p7_workspace.py, 9346df4, 1a7f899 | verified mock tests and live edit preview |
| Legacy dispatch | 18e8da0 | baseline legacy tests passed before latest changes |
| WSL launcher | scripts/start-plex7b.sh, a877037 | verified direct WSL launch |
| Original dashboard style and CLI routing | ae67c16, f42babc | dashboard verified; npm package not verified |
| Diagnostics | 10d016b, eb9f56b, 55f06d1 | verified /gpu |
| Pilot dataset | benchmarks/p7/pilot.json, c49ea4e | eight cases |
| Pilot runner | scripts/plex_p7_benchmark.py, b970fb6 | verified local run |
| Refined scoring | 9aef9d5 | verified local run |
| Baseline evidence | benchmarks/p7/baseline-001.md, 59c9335 | committed; raw JSONL local only |
| P7-01.6.2 functional evaluator and 100 cases | no implementation commit yet | pending, already approved |
| P7-TRAIN-01 | owner requested training restart | experimental direction approved; no script, dataset or adapter yet |

## Local environment and reproducibility
Windows PowerShell, Ubuntu WSL2, clone ~/plex-7b, branch research/p7-01-foundation-benchmarks. Isolated .venv-p7 Python 3.12.16; system Python 3.14.4. RTX 4080 SUPER 16376 MiB reported by nvidia-smi, torch 2.11.0+cu128, transformers 5.27.1, PEFT 0.22.0, bitsandbytes 0.51.0 (owner installation reports). GCC/G++ installed after Triton failed to find compiler. CUDA matrix multiplication succeeded. Model cached locally, pinned c03e6d358207e414f1eca0bb1891e29f1db0e242; NF4 double quant BF16, inference context 4096, output cap 1024. No automatic model downloads. Local dependency freeze p7-environment.local.txt is untracked; do not commit caches, weights or generated artifacts by default.

Latest pretraining check: uv pip check 71 packages compatible, 1704 MiB GPU used, 35 C, 7% utilization. BF16 capability/import check still awaiting successful output; first command failed due PowerShell nested quoting, not a Python failure. Use PowerShell here-string piped to WSL Python for inline code. Direct launch: wsl -d Ubuntu -- bash /home/quali/plex-7b/scripts/start-plex7b.sh /home/quali/plex-7b. Owner configured PowerShell plex function; this is local profile behavior, not proof of npm installation.

## Dashboard implementation and outstanding defects
Worker loads one model once, native chat template, greedy decoding, bounded context, streaming deltas, request IDs, health/diagnostics, cancellation and shutdown. Client uses private subprocess pipes; no network listener. Conversation keeps bounded history and evicts oldest turns on context overflow. Workspace accepts supplied code only, proposes complete source as JSON, displays diff, explicit accept/reject/undo, exclusive save-as, UTF8 BOM/CRLF preservation. No auto execution. Owner verified 5 protocol + 8 chat + 8 workspace tests; earlier legacy 9 + 16 passed (46 total across runs, not a fresh all-suite result). Live two-turn chat ~44 tok/s and correct subtraction-to-addition diff. Known defects: Ctrl+C during paste can kill worker and cause broken pipe; investigate process-group isolation and regression tests. PowerShell wrapper HOME resolution failed; direct WSL launcher works. Package manifest and npm install/build not verified. Workspace full-source JSON output limit constrains large edits; no multi-file workspace yet. Model switching registry and full research controls incomplete. Preserve these as separate maintenance tasks, not reasons to repeatedly re-run setup.

## Baseline and interpretation
Eight pilot tasks: 2 generation, 2 bug fixes, 2 exact edits, 2 multi-file. Original strict results 2 pass, 2 fail, 4 pending functional review. Refined results 4/4 structural pass among reference-source tasks, 3/8 format pass, 8/8 EOS completion. Manual review 7/8 logically correct, not executed. ASCII digit task failed because isdigit accepts non-ASCII digits. Both multi-file answers structurally equivalent after removing fences; formatting compliance remains poor. Load 11.50s; peak reserved 5.47 GiB. Raw JSONL retained on owner machine. Dataset hash aafc236d5e8be5d93ec42ac404496d8963d048e60a5df42b6dc55b501363c814. Do not call this a comprehensive model score. Preserve raw and normalized metrics separately; do not silently change pilot.

## P7-01.6.2 — already approved, incomplete
Owner verified Bubblewrap exists; Python starts in namespace, root listing lacks home/mnt, network shows only lo, prlimit starts Python, combined bwrap --unshare-all --die-with-parent --new-session --cap-drop ALL with read-only /usr and prlimit succeeds. Docker absent. These are preliminary checks, not a security audit. Implement fail-closed evaluator; no host exec/eval of model code. Restrict generated code to an explicitly validated pure-function subset or use hardened isolated execution with bounded aggregate processes, memory, CPU, wall time and output, no host mounts/secrets/network, no inherited descriptors, cleanup on timeout. Do not treat per-process prlimit as aggregate protection. Test trusted fixtures first: correct/wrong answer, syntax error, timeout, resource abuse, filesystem/network access, malformed output and missing sandbox. Distinguish infrastructure error, unsupported, timeout, functional fail and pass. Do not trust candidate stdout as proof of success. Preserve raw responses. Expand to 100 independently reviewed tasks (25 generation, 30 bugfix, 25 edits, 20 multifile), with edge cases, stable IDs, provenance and versioned hashes. Separate strict edit fidelity, format compliance, structural equivalence and executed correctness. Keep a disjoint holdout; avoid training on any evaluation prompts/solutions. Commit tests and actual evidence, then owner runs one verification command. No need for another approval.

## P7-TRAIN-01 — experimental QLoRA path
Owner explicitly requested training again. Initial plan is conservative and provisional: pinned Qwen foundation, NF4 double quant BF16, LoRA rank 16, context 1024, microbatch 1, gradient accumulation 16, LR 1e-4, initial target 100 optimizer steps. Verify CUDA/BF16 and library compatibility before implementation. Freeze base weights; adapters only. Do not overwrite original model or scratch checkpoints. Do not start a long run before a tiny forward/backward smoke proves finite loss, nonzero adapter gradients, memory headroom and checkpoint reload. Proposed steps:
1. TRAIN-01.1: environment and provenance; record versions, free VRAM, pinned model, seed and config; confirm local-only.
2. TRAIN-01.2: create licensed/provenance-tracked instruction/response training data, focus on exact edits, raw JSON, no markdown when requested, boundary conditions, bug fixes, general coding retention. Validate schema, duplicates, token lengths, contamination against pilot and future holdout. Separate train/dev/test by task family. No benchmark answers in training.
3. TRAIN-01.3: implement reproducible PEFT trainer with native chat template, assistant-only loss masking, padding masked, no silent truncation, gradient checkpointing, explicit adapter target modules, deterministic split/seed, finite loss checks, metrics and unique output directory. Keep base frozen. Log effective batch, optimizer steps, token counts, peak VRAM, loss and duration. Never silently fall back to CPU or full precision.
4. TRAIN-01.4: owner runs 1–2 optimizer-step smoke; verify trainable parameter count, memory, gradients, adapter save/reload, no base changes. If OOM, reduce context or rank and record change; do not hide failure.
5. TRAIN-01.5: controlled 100-step experiment after smoke, with periodic checkpoints, validation loss, safe interrupt/resume, no automatic deployment.
6. TRAIN-01.6: compare adapter vs base using identical pinned benchmark settings, raw outputs and separate metrics. Evaluate retention, format adherence, correctness and latency. Reject regression; retain base and adapter separately.
7. TRAIN-01.7: only after evidence and owner acceptance, integrate optional adapter loading into dashboard. Default base stays unchanged until promotion approved. Candidate comparison remains open; this experiment does not settle final foundation selection.

## Longer-term roadmap
P7-01.7 GPU evaluations; P7-01.8–01.9 candidate comparison and recommendation; P7-02 final foundation decision; P7-03 scalable curated data; P7-04 iterative QLoRA; P7-05 regression evaluation and promotion. Dashboard maintenance and packaging proceed without changing the research archive. No merge until explicit owner approval.

## Operating contract for future sessions
Read this ledger, PR head and relevant source before changing anything. Keep one active next action. Owner handles local PowerShell, assistant handles GitHub implementation. Do not ask for repeated approvals on already approved milestones. Do not end with a promise of background work: either commit concrete work, report an actual blocker, or give the next local command. Every update must state changed files/commit, verified vs pending tests, limitations, and next action. Update this ledger after each milestone. Avoid nested PowerShell quoting. Do not claim tests ran without evidence. Current immediate action: obtain successful CUDA/BF16/import output using the here-string command; then implement training dataset/trainer and smoke tests, while retaining the outstanding evaluator as a parallel prerequisite for meaningful promotion. No training has started.
