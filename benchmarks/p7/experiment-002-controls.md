# Plex 7B experiment 002 · Verified base controls

**The evaluator allows step 1.** This run used the frozen Qwen2.5-Coder-7B-Instruct foundation without an adapter. All 120 generations reached EOS. The isolated judge replay reproduced the stored score file and decision. No review-set generations were used for selection.

| Measure | Standard | File-map-v1 |
|---|---:|---:|
| Fresh responses | 100 | 20 |
| Functional passes across 100 cases | 86 | 89 |
| Multi-file functional passes | 13/20 | 16/20 |
| Correct filename sets | 15/20 | 17/20 |
| Raw JSON maps without fences | 6/20 | 18/20 |
| Exact file maps | 2/20 | 2/20 |
| Generation time | 69.552 s | 20.444 s |

Both totals include the same 21/25 generation, 28/30 repair and 24/25 scoped-edit passes. Only the 20 multi-file requests ran twice. Timings cover different task mixes. The functional totals match the [historical comparison](development-001-results.md) on these same public tasks.

## Paired review

The prompt gained three passes and lost none. On `dev1-multi-02` it separated the pack and unpack functions and fixed the shift. On `03` it removed an embedded neighboring module. On `19` it omitted the unchanged ratio file. Exact map fidelity remained low even as more outputs passed the behavioral checks.

Four multi-file requests still failed. Cases `10` and `13` included an extra file. Case `16` selected the right file but changed the closing bound instead of the opening hour. Case `18` emitted invalid JSON escapes. These public tasks remain excluded from training.

Under the [frozen plan](../../docs/PLEX-P7-002-TRAINING-PLAN.md), a standard-prompt adapter needs at least **90/100 overall and 17/20 multi-file**, retaining all 16 prompt-only multi-file passes and the 13 standard passes. Category floors, case-level loss limits, file-set checks and stopping rules also apply. A passing checkpoint earns a separate review only.

## Local evidence

The [002 evaluator](../../docs/PLEX-P7-EVALUATION.md#experiment-002) used Ubuntu run directory `~/p7-002-controls-01` for the controls and [subsequent stages](experiment-002-results.md). Trainer outputs are separate. The run ID is `bd876e21c3ad43ebbadab908ef858a71`.

| Artifact | SHA-256 |
|---|---|
| manifest.json | `ac5b6e931138bfa3bf4e8831f7fec8b0dd66a28937452a99e38c41254590ac68` |
| base.jsonl | `783ab89ab3fcaa3fa00cc8baac8f85dc13fafec2620cdbd6b8ecbb256be26883` |
| base.scores.json | `09bb6fcddffa01d5757f70bc7a7bc60f67662754f6f82487c785e7af97f51aae` |
