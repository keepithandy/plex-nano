# Plex 7B — execution ledger and continuation contract

## Continuation after #239 · December 25

The research branch below was merged in #239. Its operating notes and commands are historical.
The current comparison uses the base and the five predeclared checkpoints (10, 30, 50, 90, 100).
The training report, ten local checkpoint directories and those five weight digests were
checked in Ubuntu. All 15 original sandbox tests passed on master `14a0ea9`.
The existing pilot CLI completed 48 responses with EOS on every response. No optimizer ran.

The new public development set `benchmarks/p7/development-001.json` contains 25 generation,
30 bug-fix, 25 exact-edit and 20 multi-file tasks. The prompts, references and edge cases
were authored for this comparison after training. Only the prompts go into generation.
The public cases are for diagnosis. Independent review, semantic overlap review and any
release decision remain open. Keep these cases out of training. The final holdout stays closed.

- Frozen SHA-256 `a945568ec52d704ba69f0b939344b748f283f1014f89bef59daf00277a3187da`
- The five recorded adapters shared the same local config bytes, SHA-256
  `aae627a7a60cfc4f66ff4432082fdd833dabb6e9243ecf7a608918498299286f`.
  The new `--experiment-001` option checks those bytes, adapter weights and training data identity.
- The four suite tests and four comparison tests passed locally before generation.
  They check exact overlap and structure. Functional assertions are a separate step.

### PR #240 · restricted functional checks

At generation revision `7c1aae9`, an offline 600-response run was started with the frozen
suite. The scorer is a separate CPU process. It validates the full report and invokes
only the trusted judge in Bubblewrap. The judge installs a default-deny syscall filter
before parsing candidate data. A restricted single-function AST can run with selected
built-ins. Expected values stay in the parent. No chat or workspace code is executed.

Ubuntu WSL passed all 60 P7 tests including the original 15 isolation regressions.
All 100 authored references passed and all 30 supplied buggy inputs failed their tests.
The filter denied the trusted process, thread, network and file probes on this host.
This is bounded experimental evaluation, with no independent security audit.
The scoring step must retain unsupported results and infrastructure errors separately.

### Data separation and PowerShell verification

The Windows entry point `scripts/Invoke-Plex7BEvaluation.ps1` passed 62 local tests
and reproduced the eight-case pilot scores from a saved raw report. Its default mode
checks data and runs tests only. The trainer checks both splits for normalized prompt
matches and Python syntax matches with public reference sources, including individual
files inside JSON answers. It hashes the same bytes it validates. The historical
20/4 run and the seed 8/2 both passed the data-only check with no model imports.
Paraphrases and semantically equivalent rewrites still require review.

GitHub's Ubuntu 24.04 job could not initialize the sandbox. The Ubuntu 26.04 job
at `f9bb4fe` passed the same isolation tests with a separate startup diagnostic.
No runner security settings were relaxed.

### Development comparison and follow-up hypothesis

First full run, generation `7c1aae9`, scoring `fa69157`. All six candidates completed
100 responses each. The base passed 86 functional checks, followed by 83, 73, 74,
72 and 72 at the five recorded steps. The base passed 13/20 multi-file tasks and
step 100 passed 2/20. Generated maps sometimes combined separate files into one value.

The follow-up `file-map-v1` is an exploratory test conceived after seeing these failures.
Compare the same 20 multi-file tasks on the same six candidates, changing only the system
instruction. Require one key per changed file, no embedded headers and one terminal newline.
Compare functional passes, exact source, file-set errors, raw format and duration against
the original 20-case slice. Never pool these 120 responses with the first 600.
Keep this variant opt-in regardless of the result. No training or default changes.

### PR #240 · local results and next step

The PowerShell command completed all 120 follow-up responses at `547f3cb`. The six
functional scores on 20 tasks were 16, 12, 8, 8, 8 and 8. The base gained three
without losing a previous pass. Its exact-source score remained 2/20. See
[the measured results](../benchmarks/p7/development-001-results.md) for both runs,
timings, failure examples and raw report digests. The final local PowerShell check
passed 65 tests. The existing protocol, chat and workspace smoke scripts passed
5, 8 and 8 tests respectively. The read-only HTML reviewer binds responses to the
raw digest and presents model answers as escaped text.

**Next action** is an independent review of cases and a fresh file-boundary test
before new data or training. Keep the existing checkpoints, default base and
sealed holdout unchanged. Use the [current PowerShell guide](PLEX-P7-EVALUATION.md)
instead of the historical #239 commands below.

---

# Historical notes from PR #239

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
| P7-TRAIN-01 | owner requested training restart | trainer committed; owner reports 100-step experiment complete; evaluation pending |

## Local environment and reproducibility
Windows PowerShell, Ubuntu WSL2, clone ~/plex-7b, branch research/p7-01-foundation-benchmarks. Isolated .venv-p7 Python 3.12.16; system Python 3.14.4. RTX 4080 SUPER 16376 MiB reported by nvidia-smi, torch 2.11.0+cu128, transformers 5.27.1, PEFT 0.22.0, bitsandbytes 0.51.0 (owner installation reports). GCC/G++ installed after Triton failed to find compiler. CUDA matrix multiplication succeeded. Model cached locally, pinned c03e6d358207e414f1eca0bb1891e29f1db0e242; NF4 double quant BF16, inference context 4096, output cap 1024. No automatic model downloads. Local dependency freeze p7-environment.local.txt is untracked; do not commit caches, weights or generated artifacts by default.

Latest pretraining check: uv pip check 71 packages compatible, 1704 MiB GPU used, 35 C, 7% utilization. BF16 capability/import subsequently verified by owner (see evidence below); first command failed due PowerShell nested quoting, not a Python failure. Use PowerShell here-string piped to WSL Python for inline code. Direct launch: wsl -d Ubuntu -- bash /home/quali/plex-7b/scripts/start-plex7b.sh /home/quali/plex-7b. Owner configured PowerShell plex function; this is local profile behavior, not proof of npm installation.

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
Read this ledger, PR head and relevant source before changing anything. Keep one active next action. Owner handles local PowerShell, assistant handles GitHub implementation. Do not ask for repeated approvals on already approved milestones. Do not end with a promise of background work: either commit concrete work, report an actual blocker, or give the next local command. Every update must state changed files/commit, verified vs pending tests, limitations, and next action. Update this ledger after each milestone. Avoid nested PowerShell quoting. Do not claim tests ran without evidence. Current immediate action: P7-TRAIN-01.6, already approved; see evidence below.

## P7-TRAIN-01.6.1 — Owner-reported 100-step experiment (2026-12-24 local)
Training engine: 0762f6665a98283bc528c9b32096c4fac266cd73. Pinned Qwen/Qwen2.5-Coder-7B-Instruct revision c03e6d358207e414f1eca0bb1891e29f1db0e242. Dataset SHA-256 67a18bfa6e995017a9d40c37c2f75a694b4b47210c8126ab733990f88aec353e. NF4 double quant/BF16, rank 16, alpha 32, dropout .05, 40,370,176 trainable parameters, context 1024, microbatch 1, accumulation 16, AdamW LR 0.0001, seed 42, 20 train/4 dev, 1600 presentations. Owner reports resume 2→3 and 3→100, not uninterrupted equivalence.

| Step | Train loss | Mean dev loss (approx.) |
|---|---:|---:|
| 1 | 0.347924 | 0.428297 |
| 2 | 0.538036 | 0.335187 |
| 3 | 0.253057 | 0.226006 |
| 10 | 0.049325 | 0.062497 |
| 20 | 0.001847 | 0.040362 |
| 30 | 0.000141 | 0.034623 |
| 40 | 0.00005177 | 0.032004 |
| 50 | 0.00001758 | 0.031232 |
| 60 | 0.00001158 | 0.031292 |
| 70 | 0.0000136 | 0.032105 |
| 80 | 0.00001448 | 0.031152 |
| 90 | 0.00000932 | 0.031001 |
| 100 | 0.00000821 | 0.031253 |

Final dev losses: 0.12489199638366699, 0.00010647231101756915, 0.000008694629286765121, 0.000005979077741358196. Reload loss 0.12489199638366699; gradient norm 0.00016190935275517404; peak reserved 10456399872 bytes; steps 4–100 duration 436.415094362 s. Local root /home/quali/plex-p7-training-1798172088; final adapter under adapter/, full report report.json, checkpoints checkpoint-0010 through checkpoint-0100 at intervals of ten, each with adapter/ and recovery state. Preserve all. Full report not independently inspected. Near-zero training loss suggests memorization; dev plateau around steps 30–50; step 90 slightly better than 100. No coding improvement or production acceptance established.

Next: explicit local-only adapter loading and compatibility tests, then comparative runner, fail-closed functional evaluator, unseen holdout, local GPU evaluation and selection. No promotion or merge.

## P7-TRAIN-01.6.2 — Adapter loading infrastructure tracker

Status: IN PROGRESS; approved. Worker implementation committed at e218a2b26db1298e4eeadba1e80cafe0416e4c10 (scripts/plex_p7_worker.py). Explicit --adapter-checkpoint accepts a checkpoint root with state.json and adapter/; validates pinned base provenance, LoRA configuration and safetensors presence, hashes weights, loads PEFT locally, freezes parameters and reports adapter identity. Base remains default. Final standalone adapter directory is not yet supported. No tests or CI results verified; malformed tensor content and PEFT compatibility require regression coverage. No training or checkpoint changes performed; local integrity not independently checked. Next exact task: wire explicit checkpoint argument through scripts/plex_p7_client.py, add CPU validation and protocol regression tests, then verify local GPU loading. No owner command required until tests are ready. Do not advance milestone or merge.

### Client integration and regression coverage

Status: IN PROGRESS (approved). Client explicit keyword adapter_checkpoint and safe WSL positional forwarding implemented in 0559d22b938d41d8b0cca477bda4c50c695bd322 (scripts/plex_p7_client.py). CPU regression suite committed at 83e38689fffc3ea7330739af40799fdeb2e33260 (scripts/test_plex_p7_adapter.py), 13 cases covering metadata, missing/empty weights, pickle rejection and launch arguments. Tests not executed; CI unknown. Fixture is metadata-only, not a valid tensor file. No checkpoint changes or training; local integrity unverified. Next: execute CPU suite, harden actual safetensors validation and test worker protocol/frozen parameters, then verify live GPU loading. No standalone final adapter support yet. Owner CPU command: wsl -d Ubuntu -- bash -lc 'cd ~/plex-7b && git pull --ff-only && .venv-p7/bin/python -m unittest discover -s scripts -p test_plex_p7_adapter.py -v'. No merge or training.

### Regression reconciliation and tensor validation

Owner reported all 13 initial CPU tests passed in 0.004s after fast-forward to f1a0d56. VERIFIED for that revision only. Worker tensor header/pair/rank checks implemented at f75363be4b2f06916c471d33302c65b500d17b89; tests now use valid synthetic safetensors and add corrupt, unpaired and wrong-rank cases. Updated suite not yet executed; CI unknown. Full model-specific tensor coverage and GPU loading remain unverified. No training or checkpoint writes. Status IN PROGRESS. Next: owner runs updated CPU suite, then verify protocol identity and frozen parameters with real checkpoint. Same PowerShell command as above. No merge.

### Final evidence and closeout — P7-TRAIN-01.6.2

Status: COMPLETE for the approved checkpoint-based inference scope; runtime evidence owner-reported, not independently reproduced. Tested source revision c4f171fcccb351ac0b62fcab4756517d388c22a8. Owner fast-forwarded and ran the expanded CPU suite: 16/16 passed in 1.740 s. Live Engine load of /home/quali/plex-p7-training-1798172088/checkpoint-0100 succeeded on RTX 4080 SUPER; pinned model Qwen/Qwen2.5-Coder-7B-Instruct revision c03e6d358207e414f1eca0bb1891e29f1db0e242, step 100, adapter SHA-256 309beb9ca1b2c398d070ce35727481b7f697aaed3928a3e8d12818f182b19c9f. Trainable parameters 0; load 11.752167505 s; allocated 5723585536 bytes, reserved 5890899968, free 9826205696, total 17170956288. NF4 double quant/BF16; context 4096, output cap 1024. Client ready and generation result both reported matching model/revision/adapter identity. Prompt: Return only Python code; write a function returning the second largest distinct integer in a list or None if unavailable. Raw response:

```python
def second_largest(nums):
    unique_nums = set(nums)
    if len(unique_nums) < 2:
        return None
    sorted_nums = sorted(unique_nums, reverse=True)
    return sorted_nums[1]
```

EOS; input 37 tokens, output 46, elapsed 3.01272048 s, first token 0.899410511 s, 15.26859206002409 tokens/s, peak allocated 5764186112 bytes, peak reserved 5890899968 bytes. Correct by inspection only; not executed. Earlier base speed ~44 tokens/s is uncontrolled and does not establish adapter overhead. Default base launch arguments covered by CPU tests; no fresh base GPU run in this gate. Standalone final adapter directory not supported; explicit checkpoint roots are the chosen interface. No training or checkpoint writes performed; all other checkpoint hashes not independently checked. CI status unverified. Modified files across milestone: scripts/plex_p7_worker.py, scripts/plex_p7_client.py, scripts/test_plex_p7_adapter.py, this ledger. No local command required now. Next approved task: P7-TRAIN-01.6.3 — Comparative Evaluation Runner, one resident base, explicit checkpoint switching, identical prompts/budgets and raw metrics for base and steps 10, 30, 50, 90, 100. Do not promote adapter or merge PR #239. This closeout commit records its parent revision; its own SHA is available from Git history.

## P7-TRAIN-01.6.3 — Comparative evaluation runner

Status IN PROGRESS, approved. Initial runner scripts/plex_p7_compare.py committed at 5409fba16af028974a6fe929e753fe272503f6a0. One Engine, base first, sequential checkpoint 10/30/50/90/100 via PEFT unload without merge and reload; object identity guard, frozen parameters, preflight checkpoint validation, existing benchmark prompts/scoring, exclusive JSONL output, raw metrics and dataset/revision provenance. Functional scoring deliberately pending .6.4. Default pilot is infrastructure smoke only, not unseen holdout. No tests executed or CI verified. Next: add mock runner regression tests, validate identity against preflight hashes, explicit JSON validity and incomplete counts, and verify resident switching on GPU before acceptance. No owner command yet. No training or checkpoint changes; PR draft/unmerged.

### Comparative regression gate
Status IN PROGRESS. d0bc896021e833c42b68b80b0b4d5db4e799c44b adds preflight identity reconciliation, JSON syntax validity and incomplete counts; bc655fe1c92862dc6e3a0344df7e0552644e3d55 adds four mock regression tests (candidate prompt equality, preflight mismatch, result mismatch, nonbase engine rejection). JSON syntax validity is separate from structural equivalence; duplicate keys are handled by refined scoring, not syntax validity. No tests run yet; CI unverified. Next owner command: wsl -d Ubuntu -- bash -lc 'cd ~/plex-7b && git pull --ff-only && .venv-p7/bin/python -m unittest discover -s scripts -p test_plex_p7_compare.py -v'. After passing, verify actual resident switching on GPU with a small pilot subset before full evaluation. No training, checkpoint writes or merge.

### Resident runner acceptance
Status COMPLETE for runner infrastructure. Owner-reported revision 57675d633ed2016b0f429351a5197169ebcee434: four CPU tests passed in 0.001 s. GPU smoke on RTX 4080 SUPER completed six candidates/six responses, gen-01, identical 41 input tokens, all EOS, zero incomplete, base load 11.110429868 s. Local report /home/quali/plex-p7-resident-smoke-1798175425620844653.jsonl. Candidate metrics (output tokens, elapsed s, first token s, tok/s, peak reserved bytes, format): base 73,2.528107,.911084,28.87536,5737807872,fail; 10 63,3.144419,.105705,20.03550,5911871488,pass; 30 34,1.680820,.057175,20.22822,5911871488,pass; 50 34,1.638660,.059030,20.74866,5911871488,pass; 90 34,1.647014,.058145,20.64342,5911871488,pass; 100 34,1.656100,.056802,20.53017,5911871488,pass. All preflight and generation identities matched; hashes step10 da3b06a3945746a59a276a80a79fa54b2a1e0fbe100a8ba14a607d035e66c11e; 30 b8268e5aa362e380ef1107baf6eb08bf3fc2a7d9c1007ef5de4a21c46490803f; 50 c64409f59ddbd21cf2f29fecea405edeb67832f68d2a611d006df37af3f6bb90; 90 c51308e3affbec3bc1dfb039a87a1ec529cd832e194fa5e4b6d3d02f8d513cb6; 100 309beb9ca1b2c398d070ce35727481b7f697aaed3928a3e8d12818f182b19c9f. Base and step10 use linear counting; steps30–100 identical quadratic s.count list comprehension. No functional execution, no JSON cases, no generalization claim; cold base vs warmed adapters confounds latency; smoke bypassed CLI metadata path, full CLI verification deferred to .6.6. CI unverified. No training or checkpoint writes. Next approved .6.4 fail-closed functional evaluator; no owner command yet. PR remains unmerged.

## P7-TRAIN-01.6.4.1 — Sandbox infrastructure
IN PROGRESS. 5a6507210fc3c48c492771a224100f0df982562a: scripts/plex_p7_sandbox.py adds trusted-fixture-only Bubblewrap transport, namespaces, read-only runtime, isolated tmp, environment clearing, prlimit, timeout and output capture. Not authorized for generated code yet: AST allowlist, aggregate resource enforcement, reliable setup failure classification, trusted assertion protocol and regression tests outstanding. No tests or CI verified. Next owner command: wsl -d Ubuntu -- bash -lc 'cd ~/plex-7b && git pull --ff-only && .venv-p7/bin/python -c "import sys; sys.path.insert(0, chr(115)+chr(99)+chr(114)+chr(105)+chr(112)+chr(116)+chr(115)); from plex_p7_sandbox import probe; assert probe(); print(123)"' (prefer here-string for quoting). No training, checkpoint changes or merge.

### Sandbox runtime probe and security regression gate
Owner reported SANDBOX PROBE PASSED after fast-forward to 3e9a3efedcb1b6d2afa7c4d6ffa1a7703a5dfd72. Basic trusted execution and absence of /home and /mnt verified; not a security certification. P7-TRAIN-01.6.4.2 IN PROGRESS: 1596496956ef5f960f86cf20c6bbae19335741a8 adds scripts/test_plex_p7_sandbox.py with 15 trusted unit/runtime tests, including mandatory probe, resource limits, isolation, timeout, output and cleanup. Tests not run; CI unknown. Aggregate resource enforcement, process creation enforcement, setup error classification and AST gate remain outstanding; no model output execution. No training, checkpoint writes or merge. Next verification command (when owner requests): wsl -d Ubuntu -- bash -lc 'cd ~/plex-7b && git pull --ff-only && .venv-p7/bin/python -m unittest discover -s scripts -p test_plex_p7_sandbox.py -v'.

## PR #239 — Research foundation closeout
Owner authorized merge and requested no further large scope. Close as experimental infrastructure, not model promotion. Verified owner evidence: 100-step QLoRA run, 16 adapter tests, four comparative tests, six-candidate GPU smoke, trusted sandbox probe. Security regression suite committed but unexecuted. Base remains default. Sandbox transport is trusted-fixture-only; never execute raw model output. Deferred to separate PR: aggregate resource/process enforcement, setup classification, AST allowlist, trusted functional assertions, independent 100-case evaluation, checkpoint selection, dashboard promotion and packaging maintenance. No additional training or checkpoint writes. No independent proof of generalization or production security. Combined commit status returned no entries at 7c129f2; CI not established. Preserve historical research and local checkpoint directories. Next work: run sandbox regression suite before extending evaluator. Merge authorization supersedes earlier draft-only instruction for this PR, not the experimental promotion gate.
