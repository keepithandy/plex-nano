<a id="top"></a>

<p align="center">
  <img src="./docs/assets/plex-nano-banner.svg" alt="Plex research project" width="1200">
</p>

<div align="center">

# Plex · Local coding models & research

**Local coding assistance, open-weight model adaptation, and reproducible scratch-model research. Plex 7B is the current experimental track.**

[![Plex 7B](https://img.shields.io/badge/Plex_7B-QLoRA_research-18786c?style=for-the-badge&labelColor=151933)](#p7)
[![Console](https://img.shields.io/badge/local_console-JavaScript_edits-3567a5?style=for-the-badge&labelColor=151933)](#console)
[![Nano](https://img.shields.io/badge/Nano-27.6M_baseline-18786c?style=for-the-badge&labelColor=151933)](#nano)
[![Checkpoint](https://img.shields.io/badge/Plex_600M-M11_results-7257a5?style=for-the-badge&labelColor=151933)](#m11)

![Languages](https://img.shields.io/badge/research-HTML_%2F_CSS_%2F_JavaScript-3567a5?style=flat-square&labelColor=151933)
![Training](https://img.shields.io/badge/scratch_training-paused-52617c?style=flat-square&labelColor=151933)
[![License](https://img.shields.io/badge/license-MIT-18786c?style=flat-square&labelColor=151933)](LICENSE)

[Plex 7B](#p7) · [Model origins](#origins) · [Try the console](#console) · [Read the M11 results](#m11) · [Trace the 600M experiments](#research) · [Explore Plex Nano](#nano) · [Find your way around](#guide)

</div>

---

<a id="p7"></a>

## Plex 7B — local coding assistant and adapter research

**Plex 7B is the current experimental development track.** Unlike the original Nano and 600M models, it adapts an existing pretrained coding foundation rather than training billions of parameters from random initialization. The original scratch-trained research remains intact and is documented below.

[Research foundation PR #239](https://github.com/keepithandy/plex-nano/pull/239) has been merged into master. This establishes experimental infrastructure, not production acceptance or promotion of a trained adapter.

### Model identity and runtime

| Component | Configuration |
|---|---|
| Foundation | [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) |
| Pinned revision | `c03e6d358207e414f1eca0bb1891e29f1db0e242` |
| Adaptation | QLoRA / PEFT, frozen pretrained base |
| Quantization | NF4, double quantization, BF16 compute |
| Inference limits | 4,096 context tokens; 1,024 output-token cap |
| Decoding | Native chat template, greedy decoding |
| Default | Unmodified foundation; adapter loading is explicit |
| Execution | Local CUDA inference, private subprocess pipes, no network listener |
| Tested host | Windows PowerShell, Ubuntu WSL2, RTX 4080 SUPER (16 GB class) |
| Owner-reported environment | Python 3.12.16, PyTorch 2.11.0+cu128, Transformers 5.27.1, PEFT 0.22.0, bitsandbytes 0.51.0 |

The 7B foundation is not an independently pretrained Plex model. Its upstream weights, tokenizer and applicable upstream license terms remain distinct from the repository's MIT-licensed code. Foundation selection remains experimental.

### Local architecture

```mermaid
flowchart TD
    A[Local dashboard] --> B[Chat history and supplied workspace]
    B --> C[Private JSONL client]
    C --> D[Persistent CUDA worker]
    D --> E[Pinned quantized Qwen foundation]
    F[Optional validated local checkpoint] --> D
    D --> G[Streamed output and identity metrics]
    G --> A
    A --> H[Review proposed diff]
    H --> I[Explicit accept reject undo or save as]
```

The persistent worker loads the foundation once, supports request IDs, streaming, health diagnostics, cancellation and shutdown. Conversation history is bounded and older turns are evicted when the context budget is exceeded. Workspace editing operates on supplied source, proposes complete replacement source as JSON, displays a diff and requires explicit user action. Save-as uses an unused destination; UTF-8 BOM and CRLF preservation are supported. The assistant does not automatically discover repositories or execute generated code.

### Launching the experimental dashboard

The owner-verified route uses an existing WSL checkout at ~/plex-7b, an isolated .venv-p7 environment, CUDA-compatible dependencies and the pinned foundation already present in the local Hugging Face cache. The launcher checks these prerequisites and sets offline mode; it does not automatically download weights.

From Windows PowerShell:

```powershell
wsl -d Ubuntu -- bash -lc 'bash ~/plex-7b/scripts/start-plex7b.sh'
```

This uses the existing native WSL launcher. It is not a fresh-install recipe. A PowerShell wrapper also exists at [scripts/Start-Plex7B.ps1](scripts/Start-Plex7B.ps1), but HOME resolution previously failed on the owner setup. The npm packaging path has not been revalidated for P7. Use the direct WSL route when troubleshooting. The older console remains a separate historical workflow.

### First QLoRA training experiment

The owner completed a controlled 100-optimizer-step adaptation experiment on December 24, 2026 (local time). The base was frozen; only adapter parameters were trained.

| Training setting | Recorded value |
|---|---|
| Trainable parameters | 40,370,176 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Training context | 1,024 tokens |
| Microbatch / accumulation | 1 / 16 |
| Optimizer / learning rate | AdamW / 0.0001 |
| Seed | 42 |
| Dataset | 20 training records, 4 development records |
| Training presentations | 1,600 |
| Checkpoints | Every 10 steps through step 100 |
| Peak reserved GPU memory | Approximately 9.74 GiB |
| Steps 4–100 duration | 436.4 seconds |

| Optimizer step | Training loss | Mean development loss (approx.) |
|---:|---:|---:|
| 1 | 0.347924 | 0.428297 |
| 10 | 0.049325 | 0.062497 |
| 20 | 0.001847 | 0.040362 |
| 30 | 0.000141 | 0.034623 |
| 50 | 0.00001758 | 0.031232 |
| 90 | 0.00000932 | 0.031001 |
| 100 | 0.00000821 | 0.031253 |

The run resumed at intermediate steps; uninterrupted equivalence is not established. Near-zero training loss on such a small dataset suggests memorization, and development loss plateaus. Step 100 is not automatically the best checkpoint. Loss is not an executed coding benchmark.

<details>
<summary>Training provenance and checkpoint identity</summary>

- Training engine: `0762f6665a98283bc528c9b32096c4fac266cd73`.
- Dataset SHA-256: `67a18bfa6e995017a9d40c37c2f75a694b4b47210c8126ab733990f88aec353e`.
- Step-100 adapter SHA-256: `309beb9ca1b2c398d070ce35727481b7f697aaed3928a3e8d12818f182b19c9f`.
- Local checkpoint roots contain state.json and adapter/; the standalone final adapter directory is not currently supported by the explicit checkpoint loader.
- Weights, local reports and caches are not distributed by this README. Full local artifacts were not independently inspected.

</details>

### Evaluation and measured results

The initial eight-case foundation pilot included two generation tasks, two bug fixes, two exact edits and two multi-file tasks.

| Metric | Owner-reported result |
|---|---:|
| EOS completion | 8/8 |
| Strict format compliance | 3/8 |
| Structural equivalence on reference-source tasks | 4/4 |
| Manual logical correctness (not executed) | 7/8 |
| Model load | 11.50 seconds |
| Peak reserved GPU memory | 5.47 GiB |

One bug-fix answer incorrectly used Python's isdigit for an ASCII-only requirement. The pilot is not a comprehensive model score. See [baseline receipt](benchmarks/p7/baseline-001.md) and [pilot cases](benchmarks/p7/pilot.json).

The step-100 checkpoint was subsequently loaded on the owner GPU with zero trainable parameters during inference. The reported load was 11.75 seconds, peak reserved memory approximately 5.49 GiB, and one 46-token generation ran at 15.27 tokens/s. Its second-largest-distinct-integer function was correct by inspection, not execution.

The comparative runner then tested six candidates on one identical pilot prompt using one resident foundation:

| Candidate | Output tokens | Tokens/s | Format |
|---|---:|---:|---|
| Base | 73 | 28.88 | Fail |
| Step 10 | 63 | 20.04 | Pass |
| Step 30 | 34 | 20.23 | Pass |
| Step 50 | 34 | 20.75 | Pass |
| Step 90 | 34 | 20.64 | Pass |
| Step 100 | 34 | 20.53 | Pass |

All six reached EOS and matched their expected model identities. Later adapters used a quadratic counting approach where the base and step 10 used linear counting. Improved format on one prompt does not establish improved correctness or efficiency. Cold versus warmed execution also confounds timing.

### 100-task development comparison

[PR #240](https://github.com/keepithandy/plex-nano/pull/240) evaluated the same six candidates on [100 public development tasks](benchmarks/p7/development-001.json). The base passed **86/100** functional checks. Step 10 passed **83/100** and followed the output format on **100/100**. Steps 30, 50, 90 and 100 passed 73, 74, 72 and 72 functional checks respectively. All 600 answers reached EOS.

Multi-file edits accounted for 11 of the 14 net passes lost between the base and step 100. An exploratory prompt change on those same 20 cases improved the base from 13 to 16 passes and step 100 from 2 to 8. The default model and prompt remain unchanged. Unsupported code stays in the denominator. Independent review and fresh validation remain open.

See [full results and regression analysis](benchmarks/p7/development-001-results.md) and the [PowerShell evaluation guide](docs/PLEX-P7-EVALUATION.md). From this Windows checkout, `.\scripts\Invoke-Plex7BEvaluation.ps1` checks data and runs tests in the existing Ubuntu environment without training.

[Experiment 002](benchmarks/p7/experiment-002-results.md) stopped at step 4 under its [predeclared rules](docs/PLEX-P7-002-TRAINING-PLAN.md). Steps 1 and 2 matched the base at 86/100. Step 4 scored 85/100, losing two base passes and gaining one. The [staged evaluator](docs/PLEX-P7-EVALUATION.md#experiment-002) reproduced the stop on replay. The base remains the default.

### Verification and safety boundaries

| Capability | Evidence status |
|---|---|
| Persistent inference, chat, workspace preview | Owner-verified local operation |
| 100-step adapter training | Local training report and five comparison weight digests checked |
| Adapter validation | 16/16 CPU tests passed at recorded revision |
| Comparative runner | 48 pilot, 600 development and 120 separate prompt-probe responses |
| Sandbox regression suite | Original 15 tests plus restricted judge checks passed on Ubuntu |
| Public 100-case development suite | Measured locally, independent review pending |
| Production adapter selection / dashboard promotion | Not approved |
| Full CI and package validation | Not established |

The offline judge accepts only a restricted single-function Python syntax tree in an isolated process. It uses Bubblewrap, a syscall filter and resource limits. The parent verifies typed results. **Never pass model output to the trusted-fixture helper.** The judge has no independent security audit. Chat and workspace previews never execute model responses.

### Development roadmap

1. Independently review the 100 development cases, evaluator restrictions and data separation.
2. Test file boundaries and newline preservation on fresh supplied-code requests.
3. Compare prompt-only controls and future adapters using matched settings and report per-task regressions.
4. Select a checkpoint only after evidence supports it; retain the base default until explicit promotion.
5. Improve dashboard process isolation, large-edit handling, model registry and packaging. Known issues include Ctrl+C during paste potentially terminating the worker and incomplete multi-file workspace support.
6. Expand curated training only after evaluation and provenance gates are established.

### P7 source map

| Area | Source |
|---|---|
| Research and evidence | [Execution ledger](docs/PLEX-P7-EXECUTION-LEDGER.md) · [Foundation survey](docs/PLEX-P7-01-FOUNDATION-RESEARCH.md) |
| Dashboard | [PlexLocal.py](scripts/PlexLocal.py) · [Dashboard roadmap](docs/PLEX-P7-DASHBOARD-ROADMAP.md) |
| Inference | [Worker](scripts/plex_p7_worker.py) · [Client](scripts/plex_p7_client.py) |
| Chat and editing | [Chat](scripts/plex_p7_chat.py) · [Workspace](scripts/plex_p7_workspace.py) |
| Training | [Trainer](scripts/plex_p7_train.py) · [Expanded dataset](training/p7/expanded-001.json) |
| Evaluation | [Benchmark](scripts/plex_p7_benchmark.py) · [Comparison](scripts/plex_p7_compare.py) · [Scorer](scripts/plex_p7_report.py) · [Offline review](scripts/plex_p7_review.py) |
| Sandbox | [Transport](scripts/plex_p7_sandbox.py) · [Restricted judge](scripts/plex_p7_judge.py) · [Regression tests](scripts/test_plex_p7_sandbox.py) |
| Adapter tests | [Validation](scripts/test_plex_p7_adapter.py) · [Comparison tests](scripts/test_plex_p7_compare.py) |

The earlier training and pilot history is owner-reported. The new comparison was run locally on the same machine. Historical ledger entries describing an unmerged draft are superseded by the final [PR #239 closeout](https://github.com/keepithandy/plex-nano/pull/239).

---

<a id="origins"></a>

## 🧬 Where the weights come from

**The two historical Plex scratch models began with randomly initialized weights.** The team implemented the models in PyTorch and trained its own weights. Neither historical scratch track imports pretrained weights from Qwen, GPT, or another base model. “From scratch” describes the origin of the weights. Plex uses established Transformer designs, PyTorch, and a byte-level BPE tokenizer fitted on project data. [Training workspace](training/README.md) · [600M architecture](docs/PLEX-600M-ARCHITECTURE-REVIEW.md)

| What you’re using | Where its behavior comes from |
|---|---|
| **Plex Nano · 27,566,080 parameters** | The original scratch-trained research baseline for HTML, CSS, and JavaScript. It has its own weights and tokenizer. [Model implementation](training/src/plex_training/model.py) |
| **Plex 600M · 600,372,480 parameters** | A separate model initialized for Plex’s M7 run. M9 continued from Plex M7 weights. The M11 run started from Plex M9 weights with a fresh optimizer. The console uses the M11 step-200 checkpoint for suggestions. [M7 initialization](training/src/plex_training/plex600_m7.py) · [M9 checkpoint lineage](docs/PLEX-600M-M9-BOUNDED-EDIT-FINETUNE-2026-11-16.md) · [M11 run receipt](#m11) |
| **Local console · built-in commands** | Python handles supported rename, set, and replace commands directly. A successful built-in edit counts as an editor result. Free-form requests outside those rules can invoke the local 600M checkpoint. |

**Evidence you can inspect.** The model definitions, training procedures, and evaluation protocols are in this repository. The reported M11 measurements come from the owner’s local run. The console checks the local checkpoint against the recorded SHA-256 before inference. The checkpoint bytes are required to independently reproduce the generations. [Four-prompt results and checkpoint digest](#m11)

> [!IMPORTANT]
> The working JavaScript rename came from the console’s built-in editor. The M11 checkpoint learned to copy two familiar lines and stop cleanly. When asked to copy the same lines with a different variable name, it kept the familiar name both times. That distinction guides the [master development roadmap](PLEX-MASTER-ROADMAP.md).

<a id="console"></a>

## 💻 Historical 600M local console

Launch the installed `plex` command to open the dashboard. From a source checkout, run `npm ci`, `npm run build`, then `npm start`, or open it directly with `python scripts/PlexLocal.py`. The dashboard ships in the package and uses Python 3.12 on the tested Windows setup. Type `/clear` to redraw it, `/status` to inspect your session, or `/exit` to quit. Model suggestions use the owner's WSL environment and saved M11 weights. [Dashboard source](scripts/PlexLocal.py) · [Phase 0 smoke test](docs/PLEX_PHASE_0_BASELINE.md)

Enter these lines at the Plex prompt. The line containing only `.end` finishes the paste.

```text
paste
let value = 1;
console.log("value", value);
.end
rename value to count
diff
```

The owner’s session produced this diff. The identifier changes at its declaration and its use. The quoted label stays intact.

```diff
-let value = 1;
-console.log("value", value);
+let count = 1;
+console.log("value", count);
```

| At the prompt | What happens |
|---|---|
| `paste` or `open` with a supplied file | Load the code to edit. Use paste mode for multiline code. |
| `rename value to count` | Apply the built-in identifier rename to a supported snippet. |
| `replace "value" with "count"` | Request a literal text replacement. Use `rename` when a quoted label should survive. |
| `show` · `diff` · `undo` | Inspect the buffer, compare it with the supplied code, or reverse an edit. |
| `save as "plex-demo.js"` | Create a new copy at an unused path. |
| `discard` | Explicitly revert in-memory edits without changing the original file. |

Each successful open or paste starts a new editing session. If the buffer has unsaved edits, Plex refuses to switch sources until you save a new copy or explicitly use `discard`. Verified edits show their changed ranges in the pre-edit buffer.

**Phase 2 has started:** the editor also understands a few bounded paraphrases such as `Change the variable value to count`, `Call this variable count instead`, or `Make value equal to 3`. These are **built-in interpretations**, not Plex 600M model achievements. The [33-case development scorecard](docs/PLEX_PHASE_2_START.md) reports editor results separately from the **now measured** raw 600M outputs: **0/20 correct model edits** under both prompt formats, with **33/33 empty EOS** in each (66/66 total). The subsequent M11 prompt study recovered **2/2 familiar training copies** but **0/2 unseen copies**, and all **8/8 changed-prompt cases** ended immediately at EOS. [M11 evidence audit and M12 research-only plan](docs/PLEX_M11_FINAL_INVESTIGATION_M12_PLAN.md). Scratch-model training remains paused; no new 600M model competence is claimed. The built-in rename checks flat integer declarations and simple `console.log` calls. It explains refusals for cases such as duplicate declarations, conflicting names, or nested syntax. Use `diff` to review and `undo` to restore the previous buffer before saving a copy. Opened UTF-8 files retain their BOM and line endings in saved copies unless the requested edit changes that text. [File editing smoke test](scripts/plex_phase1_smoke.py)

In an earlier console version, “Rename value to count and keep its value at 1.” reached the checkpoint and returned EOS (end of sequence) with an empty suggestion. The current console recognizes that wording for supported snippets and prints `Built-in Python edit applied.` Requests routed to inference display `Generating locally with Plex 600M M11 step 200...`. Empty responses are reported explicitly. Incomplete `rename`, `set`, and `replace` command forms refuse rather than silently invoke the checkpoint; these safeguards are editor behavior, not improved M11 model performance.

```mermaid
flowchart TD
    A["Code supplied by the user"] --> B{"How does the console handle the request?"}
    B -->|Supported command| C["Edit the current buffer"]
    B -->|Free-form request| D["Ask the local checkpoint"]
    C --> E["Inspect the diff"]
    E --> F["Save a copy or undo"]
    D --> G["Display the suggestion"]
    D --> H["Empty response if EOS comes first"]
```

<a id="m11"></a>

## 🔬 M11 · What did the checkpoint actually copy?

The test changes one thing at a time. Both training lines use `score`, with either `0` or `1`. The two visible development probes use `value` with the same digits. Each expected answer includes the final newline. The model has to generate the line from the prompt and then emit EOS. Each of the four prompts runs through both the unrestricted and fitted-vocabulary decoders. [Four-case protocol](docs/PLEX-600M-M11-M9-READ-ONLY-BASELINE.md)

| Split | Expected line | Generated at update 200 | Exact line + EOS |
|---|---|---|:---:|
| Training | `let score = 0;` | `let score = 0;` | ✅ |
| Training | `let score = 1;` | `let score = 1;` | ✅ |
| Development only | `let value = 0;` | `let score = 0;` | ❌ |
| Development only | `let value = 1;` | `let score = 1;` | ❌ |

Both decoders gave the outputs shown above. All eight records include the final newline and report EOS. The chart counts each prompt once. [Recorded run summary](PLEX-MASTER-ROADMAP.md#measured-starting-point)

```mermaid
xychart-beta
    title "M11 update 200 · four distinct prompts"
    x-axis ["Exact line and EOS", "Correct digit", "Correct stop"]
    y-axis "Prompts passed" 0 --> 4
    bar [2, 4, 4]
```

### When did the behavior change?

The original M9 checkpoint hit the 96-token cap on **8/8 generations** under this protocol. The M11 worker measured the following gates during the completed run. A pair passes exact copying only when both lines match and terminate under both decoders. A failed pair alone does not give an individual-case count. [Starting checkpoint evidence](docs/PLEX-600M-M11-BOUNDED-WORKER.md)

| Optimizer update | Training pair exact + EOS | Development pair exact + EOS | Digit preference in both directions on both splits |
|---:|:---:|:---:|:---:|
| 25 | Fail | Fail | Fail |
| 50 | Fail | Fail | Fail |
| 100 | Pass | Fail | Pass |
| 200 | Pass | Fail | Pass |

The preference test supplies the correct answer prefix and measures which digit the model favors. Autonomous copying makes the model generate the identifier *before* it reaches the digit. At updates 100 and 200 the preference test passed, while the development pair still failed to copy. This is why the final two checkpoints missed the M11 gate.

<details>
<summary><strong>🧾 Run receipt and provenance</strong></summary>

| Field | Owner-reported value |
|---|---|
| Completed run | `plex600-m11-eos1-f68483d42b-repair1` |
| Repaired worker revision | [`89998f5f`](https://github.com/keepithandy/plex-nano/pull/218) |
| Optimization | 200 updates, EOS loss weight 1.0, fresh AdamW state from original M9 weights |
| Runtime | 88.051 seconds, peak CUDA reserved memory 10,708,058,112 bytes |
| Step-200 checkpoint SHA-256 in the eight generation records | `d7a7776de86230320f6e0e48b07dc76761c3d42ac80e4c330839e47c9ffc93dd` |
| Decoding policies | `unmasked-v1` and `fitted-vocab-v1` |

These measurements come from the owner’s completed worker summary and eight output records. An earlier attempt exited before publishing a report. Its update count is unknown and is excluded here. The two development prompts were visible probes. This run provides no final-holdout score.

</details>

<a id="research"></a>

## 🧪 Plex 600M · How the experiments led to M11

The 600M architecture has **600,372,480 parameters**. Three measurements recur in its reports: loss on known target tokens, the position where generation stops, and exact output on a supplied file. They answer different questions. [Architecture review](docs/PLEX-600M-ARCHITECTURE-REVIEW.md)

| Experiment | Observed evidence | What it tells us |
|---|---|---|
| **M7 · First local learning run** | Four updates covered 220 supervised positions. Internal validation loss fell from **10.5988 to 8.9729** across 24 records and 1,744 target positions. | The owner’s run improved target-token prediction on that validation slice. [Run receipt](docs/PLEX-600M-M7-OWNER-RESULT-2026-10-31.md) |
| **M8 · Output budget** | With the frozen tokenizer, a **96-token** budget could fit all **36** reference files. | This checks whether the evaluator gives a correct answer room to finish. The measurement requires no generated answers. [Tokenizer reproduction](docs/PLEX-600M-M8-INDEPENDENT-TOKENIZER-REPRODUCTION-2026-11-16.md) |
| **M10 · Prompt delimiter** | With the same update-10 space-trained weights, newline prompts produced **18/18** immediate stops. Space prompts produced **0/18** immediate stops. Both formats gave **0/18** autonomous exact copies. | One prompt token changed whether an answer began. Exact copying stayed at zero. [Matched-format replay](docs/PLEX-600M-M10-SPACE-REPLAY.md) |
| **M11 · M9 baseline on space prompts** | Four source lines × two decoders yielded **0/8** exact copies and **0/8** EOS stops. Most outputs repeated `r`. | Changing the delimiter alone left the original M9 checkpoint unable to finish these lines. [Baseline record](docs/PLEX-600M-M11-BOUNDED-WORKER.md) |
| **M11 · Completed contrast run** | At update 200 both decoders copied the two `score` lines, selected both digits correctly on the `value` probes and substituted the identifier on both. | The digit responded to the supplied source. Identifier transfer remains the visible failure. [Run summary](PLEX-MASTER-ROADMAP.md#measured-starting-point) |

<a id="nano"></a>

## 📊 Plex Nano · The controlled 27.6M baseline

Plex Nano began with randomly initialized weights, a **512-token context**, and a **16,384-token byte-level BPE vocabulary**. Its HTML, CSS, and JavaScript experiments asked whether a small model could preserve a user’s file while making one requested change. Its scores belong to a different model and evaluation set from M11. [Project map](PROJECT-MAP.md)

| Experiment | What improved | What the generated output showed |
|---|---|---|
| **Phase 2 · Request-grounded coding** | Held-out loss moved from **6.5057** to **2.7775** at update 25, then rose to **3.2335** by update 100. | On the original structured-plan development set, **0/18** responses passed the complete semantic check and **0/18** matched the schema. All 18 responses were present and complete. [Run](docs/PHASE-2-P2-48-FINAL-TRANSFER-RUN.md) · [Transfer evaluation](docs/PHASE-2-P2-49-UNCHANGED-BRIDGE-REEVALUATION.md) |
| **P3-02 · Small replacements** | After 100 updates, answer/EOS validation loss fell from **10.5668** to **1.5893**. | **0/36** exact development files, **0/36** preserved unrelated code. All 36 generations stopped at EOS. In **8/12** contrast groups, three different requests produced identical output. [Saved-response diagnostic](docs/PHASE-3-P3-02-D1-READ-ONLY-FAILURE-DIAGNOSTIC.md) |
| **Copy-fidelity recovery** | Teacher-forced loss fell from **7.1167** to **2.7984**. All **138/138** generations reached EOS. | Exact files remained **0/24** validation copies, **0/72** validation edits, **0/6** development copies and **0/36** development edits. [Evidence closeout](https://github.com/keepithandy/plex-nano/issues/181) |

One saved JavaScript case makes the failure concrete. The requested result contained `accountRetries = 4`, while Plex generated `settingsRetries = 5`. The model produced recognizable JavaScript and ended its answer, yet changed both the source identifier and the requested value. The same distinction matters when reading M11, which scored the identifier, digit and stop separately. [HTML, CSS and JavaScript samples](docs/PHASE-3-P3-02-D1-READ-ONLY-FAILURE-DIAGNOSTIC.md)

<details>
<summary><strong>📚 More research records</strong></summary>

| Read this when you want to know… | Record |
|---|---|
| How the scratch-model experiments began | [First experiment report](docs/PLEX-EXPERIMENT-REPORT-P1-20.md) |
| How the team closed the structured-plan evaluation | [Phase 2 closeout](docs/PHASE-2-P2-50-CLOSEOUT.md) |
| How a small file edit and its unchanged surroundings were scored | [P3-02 exact small replacements](docs/PHASE-3-P3-02-EXACT-SMALL-REPLACEMENTS.md) |
| How identifier exposure was checked before interpreting transfer | [Ancestor name collision audit](docs/PHASE-3-R2-ANCESTOR-NAME-COLLISIONS-2026-10-18.md) |
| Why the source, target newline, and final EOS matter to the 600M probe | [M11 source-conditioning proposal](docs/PLEX-600M-M11-SOURCE-CONDITIONING-PROPOSAL.md) |

</details>

<a id="guide"></a>

## 🗺️ Development and repository guide

Scratch-model training is paused. The current P7 experimental adaptation track is described above. The historical console development work starts with the existing weights and console. The first practical milestone is a dependable edit to a supplied file. The console should preserve unrelated code, show the diff, and let the user save or undo it. Later phases cover ordinary-language commands, inference review and a packaged local preview. [Master development roadmap](PLEX-MASTER-ROADMAP.md)

| Destination | What you’ll find |
|---|---|
| [Project map](PROJECT-MAP.md) | Entry points for the active Python code, experiments, and legacy TypeScript utilities |
| [Training workspace](training/README.md) | Setup, evaluation commands, and historical runbooks |
| [Model implementation](training/src/plex_training/plex600.py) | The separate 600M Transformer implementation |
| [Frozen research artifacts](training/pretraining/) | Experiment contracts, manifests, and measured summaries |
| [Research index](docs/INDEX.md) | Milestone reports, diagnostics, and supporting evidence |
| [License](LICENSE) | MIT license |

---

<p align="center"><a href="#top">↑ Back to top</a></p>
