# P7-DASH-01 — Architecture Audit & Migration Contract

Owner approved. Static audit pinned to 5cb183e373cff000a02a25a5f9686dc640c42d8e, PR #239. No runtime changes.

## 01.1 Inventory
- scripts/PlexLocal.py: ConsoleView, main, phase2_plan, verified_changes, suggest, wsl_command, generate, load_model, decode. Python terminal UI, not a web app.
- src/cli/main.ts: zero arguments call openDashboard, spawnSync with inherited stdio, Windows python then py -3, Linux python3 then python. Other CLI paths are legacy scaffolding; do not expand.
- package.json: plex maps to dist/cli/main.js; npm start same entry; package files include scripts/PlexLocal.py only, so new client modules need explicit inclusion. Node 24 required by metadata.
- scripts/plex_phase1_smoke.py and plex_phase2_smoke.py: subprocess-based isolated Python tests, deterministic edits, UTF-8/BOM/CRLF, original protection, refusal, undo, 33-case frozen scorecard and raw model provenance.
- AGENTS.md and PROJECT-MAP.md: supplied code only; no autonomous repository agent; preserve historical artifacts. Owner-approved 7B direction requires coordinated current identity updates before release, not rewriting research.

## 01.2 Current flow and risks
main holds source, original, source_path, BOM, history, pending and last_saved in memory. Slash commands handled first. Free-form requests require a supplied buffer; phase2_plan either returns verified edit, raises refusal, or routes to suggest. On Windows suggest launches a fresh WSL subprocess with JSON input and captures entire output. wsl_command hardcodes Ubuntu, /home/quali/plex-nano and uv training project; converts drive path manually. Linux calls generate directly. generate loads tokenizer and checkpoint every request, enforces 1024 minus 96 token budget; load_model checks SHA-256 then moves to CUDA. No persistent worker, chat history, streaming or explicit timeout. UI hardcodes 600M identity. Pending suggestions accepted only after EOS, but EOS alone does not establish valid code. Save-as uses exclusive create, refuses original and existing files. Preserve these invariants. Current source-switch guard and refusal behavior must not silently change.

## 01.3 Proposed file-level implementation
- scripts/plex_p7_worker.py (new): isolated GPU imports, pinned Qwen model, NF4/BF16/double quant, native template, single resident model, inference mode, bounded context (initial 4096 total, up to 1024 output), cooperative stopping criteria, metrics and structured errors.
- scripts/plex_p7_client.py (new): standard-library Popen transport, explicit argument list, concurrent stdout/stderr draining, request IDs, deadline, shutdown and mockable backend. Python subprocess reference: https://docs.python.org/3/library/subprocess.html.
- scripts/PlexLocal.py: retain existing editor and legacy adapter; add explicit chat/edit mode, /model, /status, /reset, /cancel where input architecture permits; model identity from backend. Keep existing legacy behavior available through explicit mode. New chat may work without supplied file; edit mode requires supplied context. Do not parse prose as replacement code; require structured full-file proposal, validate shape and source digest, preview diff, explicit acceptance; reject truncation, stale buffer or malformed output.
- scripts/Start-Plex7B.ps1 (new): configurable WSL distro and Linux checkout, launch terminal UI with Windows Python or documented WSL fallback; no installs or downloads without consent.
- package.json and src/cli/main.ts: package new client modules and explicit launch mode; retain existing CLI tests and legacy flags. Worker lives in Linux checkout, not Windows package. Update README/help/current identity only when behavior exists.
- scripts/plex_p7_smoke.py (new): fake worker protocol and editor integration tests; no CUDA needed. Separate owner GPU acceptance script; do not execute generated code.

## 01.4 Transport and lifecycle contract
Version 1 UTF-8 newline-delimited JSON over private child stdin/stdout, stderr for logs; no listening socket. Envelope fields version, id, type, payload. Client requests health, generate, cancel (target ID), shutdown. Worker events ready, started, delta, result, error, cancelled; exactly one terminal event per generation; result includes model ID/revision, stop reason, tokens, elapsed, first-token latency, peak allocated/reserved bytes. Never treat stderr as protocol. Bound frame size and input token budget; reject unknown versions/types, duplicate IDs and concurrent generation with structured error. Worker state unloaded/loading/ready/generating/failed/stopping. Reader remains responsive during generation; cancel signals stopping criteria, timeout escalates to terminating only owned child and confirms exit; no global WSL shutdown. EOF triggers cleanup. Client drains stderr concurrently and sanitizes terminal control sequences. No silent legacy fallback. Default no prompt persistence or telemetry.
Config precedence explicit flags > environment > defaults; WSL Ubuntu, checkout ~/plex-7b resolved inside Linux, interpreter .venv-p7/bin/python. Validate paths without interpolating user input into shell commands. Candidate revision c03e6d358207e414f1eca0bb1891e29f1db0e242; cached local weights, explicit opt-in for downloads; verify actual kernel cache/offline behavior (prior smoke fetched auxiliary kernels). Missing CUDA, compiler, cache, dependency, OOM and worker crash have distinct actionable errors. Legacy environment remains untouched. Initial 7B default only for explicit new launcher until acceptance; legacy plex entry remains unchanged until approved migration.

## Regression and acceptance matrix (not executed)
- Existing phase1/phase2 smoke suites and npm test: unchanged behavior, frozen evidence and original-file protection.
- Fake worker: two requests one load, streaming order, UTF-8, malformed frames, stderr noise, EOF, timeout, cancel, shutdown, busy, crash and restart.
- Editor: chat without file, supplied-file edit preview, stale digest rejection, malformed/truncated response, undo, BOM/CRLF, save-as, deterministic provenance, no automatic execution.
- Owner Windows/WSL: one-command launch, paths with spaces, missing distro/interpreter/cache, two warm requests, cancel, exit and GPU memory release.
- GPU: compare same pinned smoke prompt; record cold load separately from warm latency, actual stop reason and memory. Existing owner smoke 36.44 tokens/s and 5.30 GiB allocated is reference only, not a guaranteed threshold.
- Security: no network listener, no generated shell execution, no automatic writes, no secrets or weights committed.

## Closeout
Static architecture and migration contract delivered. No tests run, no runtime changes, no final foundation selection, no training, no merge. Full CI workflow inventory and installed-package launch verification remain implementation preflight; local WSL lifecycle and offline auxiliary kernels require owner validation. Proposed protocol and file names are design decisions, not existing interfaces.

Next approval: P7-DASH-02.1 — Persistent 7B Inference Worker.
