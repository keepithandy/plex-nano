# Plex 7B experiment 002 · Adapter training plan

**Proposed protocol. No training authorization.** Keep the frozen foundation as the default. This experiment asks whether a short, fresh QLoRA run improves correct supplied-file edits beyond what a better prompt alone achieves, while retaining ordinary Python coding ability.

[Experiment 001 results](../benchmarks/p7/development-001-results.md) · [002 data review and verification](PLEX-P7-002-DATA-REVIEW.md) · [Trainer](../scripts/plex_p7_train.py)

In experiment 001 the base passed 86/100, step 10 passed 83 and step 100 passed 72. Multi-file passes fell from 13/20 to 2/20. A prompt change alone brought the base to 16/20 on that same slice. Those are historical observations. All decisions below use newly collected matched controls. Thresholds are conservative research choices, not estimates of statistical significance.

## 1. Lock the inputs before the first update

| Item | Frozen choice |
|---|---|
| Foundation and tokenizer | Qwen/Qwen2.5-Coder-7B-Instruct at `c03e6d358207e414f1eca0bb1891e29f1db0e242`, local offline cache |
| Training input | [expanded-002.json](../training/p7/expanded-002.json) · SHA-256 `6d1a0e71b0ed8afd9860d2dc296ba11377ddb0dcf21456df3102a890c7d07310` |
| Training and loss | 280 train rows only. Use the other 35 for dev loss only. Assistant-token loss, 1,024-token training limit |
| Checkpoint selection | [development-001.json](../benchmarks/p7/development-001.json) · SHA-256 `a945568ec52d704ba69f0b939344b748f283f1014f89bef59daf00277a3187da` · 100 public cases |
| Final diagnostic | [review-002.json](../benchmarks/p7/review-002.json) · SHA-256 `347ed5a0faeb5fcac6fe2bb0c476a62143bd03e3492372fd91442f18294a1bda` · 35 public cases, scored only after one candidate is locked |
| Quantization | Frozen 4-bit NF4, double quantization, BF16 compute, gradient checkpointing |
| Fresh LoRA | Rank 16, alpha 32, dropout 0.05, no bias. Target q, k, v, o, gate, up and down projections |
| Updates | Existing AdamW at constant 0.0001, global gradient norm clipped to 1.0, 16 single-example microbatches per update, seed 42, sampling with replacement |

Retain the trainer settings to limit changes from experiment 001. The main safeguards are small stages and behavioral checks. Never resume an experiment 001 checkpoint, merge weights, modify Nano, or access the sealed project holdout.

### Readiness gates

1. Reproduce the [offline data checks](PLEX-P7-002-DATA-REVIEW.md#verification) and P7 tests in the intended environment. Verify hashes and record the actual source snapshot, package versions, GPU, free space and run ID. Hash uncommitted inputs as well as recording the Git revision.
2. Use the [002 evaluator](../scripts/plex_p7_eval_002.py) and [operating guide](PLEX-P7-EVALUATION.md#experiment-002). Keep the historical [collector](../scripts/plex_p7_compare.py) and [report verifier](../scripts/plex_p7_report.py) pinned to experiment 001. Check base-only collection, one staged checkpoint at a time, both prompt profiles, both evaluation suites and replay across distinct stage directories.
3. Test rejection of stale or mismatched data, weights, configuration, step, parent checkpoint, missing/duplicate results and prompt drift. Verify the judge against references and prove the stop rules with synthetic scores. Record the exact prompt strings and hash the protocol before generation.
4. Collect both development controls below, verify complete results, then obtain separate training authorization. Do not change thresholds in response to baseline scores. If a control leaves too little room to meet the gates, record that outcome and keep the base.

## 2. Run one stage at a time

The only allowed cumulative optimizer targets are **1, 2, 4, 8, 12 and 16**. Each target ends the trainer process. Score it before deciding whether to resume. Never launch one uninterrupted 16-step job.

| Target | New updates | Total draws | Distinct rows | Paired families | Purpose |
|---|---:|---:|---:|---:|---|
| 1 | 1 | 16 | 16 | 13 | Verify save, reload and first behavioral change |
| 2 | 1 | 32 | 32 | 20 | Detect rapid regression |
| 4 | 2 | 64 | 59 | 31 | First short-run decision |
| 8 | 4 | 128 | 105 | 36 | Check whether benefits persist |
| 12 | 4 | 192 | 141 | 40 | First scheduled check with all families sampled |
| 16 | 4 | 256 | 171 | 40 | Hard ceiling |

Exposure is a deterministic replay of the current trainer's 16 draws per step using `random.Random(42 + zero_based_step)` and the frozen row order. The cap covers about 61% of distinct training rows. This pilot tests early behavior. It cannot establish the value of a full pass through the data.

For each authorized stage explicitly supply the frozen dataset, a fresh output directory, the cumulative target as `--steps` and that same target as `--checkpoint-every`. Stage one starts from the base. Later stages use `--resume` only on the previous accepted stage's trusted local `checkpoint-NNNN` directory. Verify optimizer state, RNG state, parameter order, cumulative metrics and parent hash. Use the numbered checkpoint for comparisons. Require the trainer's final reload check to pass. Preserve all checkpoints, including rejected ones, and never overwrite a partial run.

## 3. Compare against both base controls

Use the same local inference worker, model revision, tokenizer, quantization, case order and user messages. Use greedy decoding, 4,096-token inference context and up to 1,024 new tokens. Start each comparison from a clean base. Apply adapters without merging. Verify the model and adapter identity for every response.

| Arm | Standard prompts | Frozen file-map-v1 prompt |
|---|---|---|
| Base | All 100 development cases | Same 20 multi-file cases |
| Each completed checkpoint | All 100 development cases | Same 20 multi-file cases |

Use the [existing system prompts](../scripts/plex_p7_benchmark.py) verbatim. Only the multi-file system instruction changes. The prompt-only total combines the 80 standard non-map cases with the 20 alternate map cases. Calculate the same total for each adapter as a diagnostic. **Select only a standard-prompt adapter.** The alternate adapter result cannot rescue a failed primary comparison. Cache verified base outputs for the frozen environment. If the environment changes, suspend comparisons until a matched baseline is re-established.

At most 840 development responses are needed across the base and six checkpoints, excluding retries for infrastructure failures. Keep case-level raw outputs and paired transitions. For each arm record:

- Typed functional passes overall and by generation, repair, scoped edit and multi-file category. Count unsupported, malformed, incomplete and wrong-file responses as failures. A judge infrastructure failure invalidates the comparison.
- IDs gained and lost against each relevant control. For file maps, count missing, extra and misplaced files, invalid maps, exact matches and structural matches separately. Inspect edits for unrelated changes. A parseable response alone earns no functional credit.
- Mean of the 35 per-example dev losses, step loss, unclipped gradient norm, peak GPU memory, generated tokens, time to first token, total generation time and tokens per second. Separate cold loading from warm generation. Timing is descriptive unless repeated under matched conditions.

## 4. Apply the following rules in order

Compare each standard checkpoint with the newly measured standard base. A **loss** here means a case the base passed and the adapter failed, even if another case improved. A file-set failure means the response cannot be parsed as a unique-key string map with exactly the requested filenames, after the evaluator's normal fence handling.

1. **Invalidate and pause** on any identity or digest mismatch, incomplete collection, failed judge infrastructure, failed reload or resume check, nonfinite loss or gradient, zero gradient norm, CUDA failure or missing evidence. Preserve the failure record. Never score partial data or skip ahead. An EOS failure with a recorded response is a model outcome, not a missing record.
2. **Reject this checkpoint and stop training** if any standard response fails to reach EOS, two or more base passes are lost across the 100 cases, any base-passing multi-file case is lost, or any previously correct filename set becomes incorrect. Also reject and stop if mean dev loss exceeds the best earlier accepted mean by more than 10%. Step 1 establishes the first loss reference.
3. **Stop for lack of progress** after two consecutive checks with neither a new best standard functional total nor a new best multi-file pass count nor at least a 1% drop from the best earlier accepted mean dev loss. Initialize behavioral bests from the standard base and start the patience counter at zero after step 1. Update bests only after comparing with prior records. Never continue on falling loss when a behavioral stop fired.
4. **Stop early for success** as soon as the eligibility gates below are met. Otherwise stop at step 16 even if dev loss is still falling. A rejected checkpoint cannot be selected. Apply eligibility to any valid checkpoint triggering a patience or cap stop before closing the run.

### Eligibility for the one-time review

Require all of the following for the same standard checkpoint.

- At least **two more functional passes out of 100** than the standard base and **one more** than the prompt-only base total.
- At least **one more multi-file pass out of 20** than each base control, with no lost multi-file passes against either control.
- No reduction in generation, repair or scoped-edit category totals versus the standard base. No more than one lost standard-base case across the entire suite.
- No new file-set failures versus either base control and no new incomplete responses.

Lock the earliest eligible step, its configuration and weight digests, and the exact comparison records. If none qualifies, end the experiment with the base retained and do not generate review responses. No checkpoint shopping, extension or prompt tuning within this protocol.

## 5. One-time review and outcome

After locking the candidate, run both arms on all 35 review cases and repeat the 15 multi-file cases with file-map-v1 for both arms. This yields 100 responses. Construct each alternate total from 20 unchanged non-map cases and 15 alternate map responses. Report the 10 one-file and five two-file edits separately, plus paired results for each of the five related operation families.

Advance to **opt-in consideration only** if the standard adapter gains at least one functional pass over each base total, loses no case passed by either base control, and has no new file-set errors or incomplete responses. Inspect every changed pass/fail outcome and all multi-file edits for preservation of unrelated code. Any unintended edit blocks advancement. Report observed latency and resource costs alongside any quality gain.

A tie, regression or ambiguous result keeps the base. Do not retry another checkpoint on these review tasks. Publish a local run record with the stopping reason, all measured steps, raw report hashes, per-case differences and limitations. The public synthetic review shares templates with training and has only five paired families. Even a pass warrants independent evaluation before a default change. No release, deployment or further training is authorized by this plan.
