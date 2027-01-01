# Evaluate Plex 7B adapters

## Experiment 002

The [002 evaluator](../scripts/plex_p7_eval_002.py) follows the [staged plan](PLEX-P7-002-TRAINING-PLAN.md). Its decisions control which comparison may run next. It never starts the trainer, merges adapters or changes the default model. Training authorization is separate. For the historical six-candidate comparison, see [experiment 001](#experiment-001).

From the Windows checkout, use the existing Ubuntu environment. The no-argument command checks offline data and tests without generating responses. For collection choose a **new** private directory under an existing WSL parent. Example paths below must be replaced with the actual Linux paths. Run each action separately.

| Action | When to use it |
|---|---|
| `base` | Collect the standard base on 100 development tasks and the prompt-only control on the 20 file maps. Requires GPU inference. |
| `stage` | After a separately authorized training stage, supply its numbered checkpoint directory. Collect the same 120 responses for that adapter. |
| `verify` | Replay the recorded comparisons with the isolated judge and recompute decisions without model inference. |
| `review` | Only after a `review` decision. Collect 35 standard and 15 alternate responses each for the base and locked adapter, once. Requires GPU inference. |

```powershell
.\scripts\Invoke-Plex7BEvaluation.ps1
$run = '/home/me/p7-002-eval'
.\scripts\Invoke-Plex7BEvaluation.ps1 -Experiment002 base -RunDirectory $run
```

After a stage has been trained separately, pass the actual checkpoint path. Later checkpoints may be in different output directories.

```powershell
.\scripts\Invoke-Plex7BEvaluation.ps1 -Experiment002 stage -RunDirectory $run -Checkpoint /home/me/stage-1/checkpoint-0001
.\scripts\Invoke-Plex7BEvaluation.ps1 -Experiment002 verify -RunDirectory $run
```

Only when the decision locks an eligible checkpoint, use the one-time comparison.

```powershell
.\scripts\Invoke-Plex7BEvaluation.ps1 -Experiment002 review -RunDirectory $run
```

Under Ubuntu the equivalent entry point is `~/plex-7b/.venv-p7/bin/python -B scripts/plex_p7_eval_002.py verify --run /home/me/p7-002-eval`. Substitute the action and add `--checkpoint` only for a stage.

### Interpreting a run

- `stage` gives the next allowed cumulative step among 1, 2, 4, 8, 12 and 16. The evaluator checks the sequence and previous decisions. It does not prevent someone from invoking the standalone trainer independently.
- `reject` ends the run on a hard regression. `retain-base` ends it on insufficient headroom, exhausted patience, the step limit or a failed review. `review` locks one step and weight digest. `manual-inspection` requires examining all changed outcomes and file edits for unintended changes before opt-in consideration.
- The manifest pins the run ID, input and protocol hashes, code files and package versions. Each JSONL includes the previous record digest, exact messages, hardware diagnostics and raw outputs. Each score file includes the raw digest, per-case grades, paired gains and losses, new filename errors and the decision. The alternate summary's functional denominator covers only file maps. Its `combined_passes` reuses the standard non-map outcomes. Misplaced functions are flagged by name. Inspect semantic swaps manually.
- Keep the original stage directories and frozen environment available for replay. The trainer emits an `experiment_002` receipt only for the exact expanded-002 digest. The evaluator checks the sibling final adapter, report, checkpoint state, configuration, parent hashes and cumulative metrics. It hashes optimizer files without deserializing them. Use trusted local runs only. These consistency checks cannot authenticate a fully rewritten history.
- On an error, pause. If raw collection finished but scoring failed, correct the judge issue and run `verify` to complete the missing last score. Partial raw files, modified scores and out-of-order stages block progression. Preserve incomplete artifacts for diagnosis. Do not regenerate review tasks to seek another result.

## Experiment 001

[Results and case analysis](../benchmarks/p7/development-001-results.md) · [100 development tasks](../benchmarks/p7/development-001.json) · [Experiment history](PLEX-P7-EXECUTION-LEDGER.md)

This evaluation asks whether the first QLoRA run improves the code returned for a supplied request. It compares the frozen Qwen2.5-Coder-7B-Instruct foundation and steps 10, 30, 50, 90 and 100. The checkpoints were specified in #239. The default model is unchanged.

## Windows PowerShell

Run these commands in the Windows checkout of this branch. The wrapper uses the source in **this checkout** and the existing Python environment under `~/plex-7b/.venv-p7` in Ubuntu WSL. It passes arguments directly to WSL without an intermediate shell. Use `-PythonPath` or `-Distro` for a different environment. Linux paths must be absolute.

**Check data, the sandbox and the tests without GPU inference.** This is the default operation.

```powershell
.\scripts\Invoke-Plex7BEvaluation.ps1
```

**Rescore an existing raw comparison without loading any model.** Supply the JSONL path printed by the collection command. The scorer recognizes the frozen suite by digest.

```powershell
.\scripts\Invoke-Plex7BEvaluation.ps1 -Rescore /home/me/comparison.jsonl
```

**Collect and score fresh responses.** Supply the directory containing the five checkpoint directories, each with its original `state.json` and `adapter/`. The pilot generates 48 responses. The default development set generates 600.

```powershell
$run = '/home/me/plex-p7-training-RUN'
.\scripts\Invoke-Plex7BEvaluation.ps1 -CheckpointRoot $run -Suite pilot
.\scripts\Invoke-Plex7BEvaluation.ps1 -CheckpointRoot $run
```

The separate, exploratory `-FileMapProbe` option changes the JSON system message
on just the 20 multi-file requests. It never changes the original run. Use
`.\scripts\Invoke-Plex7BEvaluation.ps1 -CheckpointRoot $run -FileMapProbe` to repeat it.

The wrapper prints new report paths under the Linux home directory. Set `-OutputDirectory` to an existing Linux directory to change this. Keep the raw JSONL private. It contains model responses and local checkpoint paths. Saving scores never overwrites the raw input. A partial run cannot be scored as complete.

**Review answers side by side.** To create an offline HTML file, use matching JSONL
and score paths from the same run. The viewer checks the raw file digest, escapes the
responses as text and uses native disclosure controls. Open a task to see the request,
reference, behavioral checks, six raw answers and timings. Clear the filter to see all
tasks. Keep this file local too.

```powershell
New-Item -ItemType Directory -Force -Path .\benchmark-results | Out-Null
wsl.exe -d Ubuntu --exec /usr/bin/python3 -B scripts/plex_p7_review.py --input /home/me/comparison.jsonl --scores /home/me/comparison.scores.json --output benchmark-results/review.html
```

### Native Ubuntu alternatives

The local evaluation host used Ubuntu 26.04, Bubblewrap 0.11.1, system Python 3.14.4, libseccomp and util-linux prlimit. Generation used the existing Python 3.12.16 P7 environment, the offline model cache and CUDA. The scorer needs a working Linux user namespace and the packages above. It uses the standard library in the parent. If the runtime is unavailable, stop and resolve the setup issue. Do not bypass isolation or run generated source in a shell.

```bash
PY=~/plex-7b/.venv-p7/bin/python
"$PY" -B -m unittest discover -s scripts -p 'test_plex_p7_*.py' -f
"$PY" -B scripts/plex_p7_compare.py --experiment-001 \
  --checkpoint-root "$RUN" --dataset benchmarks/p7/development-001.json --output "$RAW"
"$PY" -B scripts/plex_p7_report.py --input "$RAW" --output "$SCORES"
```

Set `RUN` to the checkpoint root and `RAW` and `SCORES` to distinct unused paths. For the pilot, use `benchmarks/p7/pilot.json`. The original pilot CLI report predates config pinning. The scorer allows that legacy metadata only for the original pilot digest and still checks the five weight hashes. This comparison is tied to experiment 001. A new training run needs a new reviewed identity record.

## How to read the scores

- **Functional** counts tasks that pass every authored call, after removing one outer Markdown fence if present. Types are significant, including booleans versus integers. Mutating the supplied arguments fails. Multi-file responses must supply exactly the requested filenames and pass every changed function's tests. The judge never writes returned filenames to disk. These tasks check related functions separately and do not emulate a project import graph.
- **Format** counts unfenced, parseable Python or an unfenced JSON object mapping names to source strings. JSON with duplicate keys fails. Format alone says nothing about behavior.
- **Exact** compares the raw complete single-file edit ignoring trailing LF characters, or the decoded JSON filename-to-source mapping including source newlines. The denominator is the 45 edit and multi-file cases.
- **Structural** compares Python syntax trees after optional fence removal on the same 45 cases. This ignores comments and most whitespace. An edit can work yet violate the request to preserve all unrelated text.
- **Completion and efficiency** include EOS, output tokens, total generation seconds, tokens divided by those seconds, median latency, median time to first token and peak reserved GPU bytes. Model loading and offline scoring are excluded. A single fixed-order run cannot isolate a causal speed effect.
- **Case evidence** records each outcome. `wrong_answer@3` means the third vector for that function failed. Unsupported syntax, wrong file sets, malformed outputs, timeouts and other rejections stay in the denominator. Infrastructure failures abort the report. A gain or loss is a change in the set of tasks passing every functional check versus the base.

The original pilot has vectors only for two generation and two bug-fix cases. Its other four tasks receive fidelity and structure grades only. Training loss and pilot counts must stay separate from development results.

## Trust and data boundaries

The public development set was authored for #240 after training and frozen at `7c1aae9` before collecting responses. Only the system instruction and user prompt are sent to the worker. Reference code, inputs and expected outputs remain outside the prompt. The dataset is a development aid with known answers. It awaits independent review and has no standing as a sealed test or a cross-model leaderboard.

Generation never invokes the judge. For scoring, the parent validates the dataset, model, adapter fingerprints, settings, ordered response coverage and footer. It recomputes scores instead of accepting success flags from a report. The raw report hash identifies the bytes scored. Local metadata is evidence supplied by the operator, not a cryptographic attestation of inference.

The fixed judge receives only source, a function name and arguments. Bubblewrap isolates namespaces and clears the environment. After reading bounded input, the judge installs a default-deny syscall filter before parsing candidate Python. It cannot create new processes or threads, open files, create sockets or run another program. The single candidate process has 2 CPU seconds, 5 seconds of wall time, a 256 MiB address space and a 16 KiB combined output rejection threshold. A readiness marker distinguishes setup failures. The trusted-fixture helper remains for tests only.

The judge accepts a single restricted Python function with selected built-ins and methods. It rejects imports, decorators, arbitrary attribute access, nested functions, annotations and other unsupported constructs. It builds only that function from the validated syntax tree. The parent compares returned values against expected values. Unsupported answers may be correct outside this subset. This experimental evaluator has no independent security audit. Never use it as a general execution service or connect it to chat.

## Before preparing the next run

The [experiment 002 data review](PLEX-P7-002-DATA-REVIEW.md) records the expanded candidate, separate review cases and offline verification commands. The [proposed training plan](PLEX-P7-002-TRAINING-PLAN.md) describes the new checkpoint schedule and required evaluation support. Use `training/p7/expanded-002.json` to check that candidate. The command below reproduces the original experiment 001 data check.

The trainer validates both splits and checks normalized prompts and Python syntax against public evaluation material. It also checks individual Python sources inside JSON answers. To run the same checks without importing the ML stack, creating an output directory or starting an optimizer, use the following command in the checkout.

```powershell
python -B -S scripts/plex_p7_train.py --check-data --dataset training/p7/expanded-001.json
```

A clean check cannot detect every paraphrase, transformed solution or related task family. Review provenance, permissions and semantic leakage separately. Do not train on these cases, copy their answers into a corrective dataset or use the sealed final holdout to tune a checkpoint. This PR leaves experiment 001 and the 27M and 600M research artifacts intact.
