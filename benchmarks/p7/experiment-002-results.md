# Plex 7B experiment 002 · Stopped at step 4

**Keep the base as default.** The step 4 adapter lost two standard-base passes. The [predeclared rule](../../docs/PLEX-P7-002-TRAINING-PLAN.md) rejected it even though it gained another case. The evaluator replayed all 480 responses and reproduced the stop. No steps beyond 4 or review-set generations ran.

| Candidate | Mean dev loss | Standard /100 | Multi-file /20 | Format /100 | Exact edits and maps /45 | Alternate total /100 | Standard tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | — | 86 | 13 | 19 | 14 | 89 | 44.13 |
| Step 1 | 0.726090 | 86 | 13 | 24 | 17 | 89 | 21.33 |
| Step 2 | 0.619658 | 86 | 13 | 62 | 26 | 89 | 21.37 |
| Step 4 | 0.395217 | 85 | 13 | 99 | 30 | 88 | 20.33 |

All 120 responses per candidate reached EOS. The alternate total combines 80 unchanged non-map results with the 20 file-map-v1 responses, which scored 16/20 in all four runs. Throughput is descriptive for this RTX 4080 SUPER run. Each adapter matched the first validation example's loss after reload. Training used 64 draws through step 4, covering 59 distinct rows from 31 paired families.

## Paired review

Steps 1 and 2 preserved exactly the base functional pass sets under both profiles. Step 2 achieved more exact matches while running at about half the base throughput. Neither checkpoint qualified for review. The final standard category counts were 20/25 generation, 28/30 repair, 24/25 scoped edit and 13/20 multi-file.

- **Lost dev1-fix-05.** The adapter omitted the inclusive end element of a list window.
- **Lost dev1-gen-11.** It padded the daily minute count instead of returning hours and minutes.
- **Gained dev1-fix-01.** It handled a zero-length tail without an exception statement. The base had an unsupported exception branch for negative inputs, outside the specified input domain. This gain reflects judge compatibility and does not establish improved behavior on valid inputs.

Lower dev loss and stricter formatting did not yield a functional improvement. Standard structural matches stayed at 36/45. No checkpoint added new filename-set errors. The result is limited to the public development suite and the tested early schedule.

## Local evidence

Use the [verified control run](experiment-002-controls.md) and [replay instructions](../../docs/PLEX-P7-EVALUATION.md#experiment-002). Ubuntu artifacts are under `~/p7-002-controls-01` and `~/p7-002-training-01/stage-NNNN/checkpoint-NNNN`. Keep all three stages for diagnosis. The terminal run must not be resumed.

| Step | Adapter weights SHA-256 | Raw comparison SHA-256 |
|---|---|---|
| 1 | `ccd2979bceefba5a432c2a1ea4c9a759df7855fd0f4bbc239b6552c2436b42d1` | `d8e6c82797470e9583ce8672c9ddfe7ae9a1bea2fa3bfebd66dbdb29adb6c17b` |
| 2 | `7794146f9858480850c7e34a723f8e96d53b7bb526a85fc684e085428deb4389` | `7c2a3aa2893d79504d92f1a1792c75282bdb4ebbc7eb1f4f8a728bf32bb8bf8b` |
| 4 | `266fe75586c92405d437e497af50a896959c572b348595711a2cc8617d4b2536` | `e6b5aa6b504a6c9bebbf83b776ef867dffe73cc99fb3b3b94cb17531ce4e8a60` |
