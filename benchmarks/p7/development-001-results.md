# Plex 7B · Experiment 001 comparison

December 25, 2026 · [Reproduce the comparison](../../docs/PLEX-P7-EVALUATION.md) · [Development cases](development-001.json) · [Research ledger](../../docs/PLEX-P7-EXECUTION-LEDGER.md)

**Keep the base as the default.** It passed the most functional checks and had the highest observed generation throughput. Step 10 was the strongest adapter on these checks. It followed the response format on every request, but lost five base passes and gained two. This is a diagnostic on a public development set. It does not establish independent generalization or justify promotion.

## What changed after training

Every candidate reached EOS on all 100 tasks. The numbers in the first four columns are behavioral passes. The last two columns count changes in which tasks passed relative to the base.

| Candidate | Generate /25 | Fix /30 | Edit /25 | Multi-file /20 | Total /100 | Gained | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 21 | 28 | 24 | 13 | **86** | — | — |
| Step 10 | 20 | 28 | 24 | 11 | **83** | 2 | 5 |
| Step 30 | 20 | 27 | 24 | 2 | **73** | 2 | 15 |
| Step 50 | 20 | 27 | 24 | 3 | **74** | 2 | 14 |
| Step 90 | 20 | 26 | 24 | 2 | **72** | 1 | 15 |
| Step 100 | 20 | 26 | 24 | 2 | **72** | 1 | 15 |

### Presentation and fidelity

| Candidate | Raw format /100 | JSON maps /20 | Exact edits /25 | Exact maps /20 | Structural /45 | Unsupported /100 |
|---|---:|---:|---:|---:|---:|---:|
| Base | 19 | 6 | 12 | 2 | 36 | 5 |
| Step 10 | 100 | 20 | 23 | 2 | 35 | 7 |
| Step 30 | 98 | 18 | 23 | 1 | 26 | 5 |
| Step 50 | 98 | 18 | 23 | 1 | 27 | 5 |
| Step 90 | 98 | 18 | 23 | 1 | 26 | 5 |
| Step 100 | 98 | 18 | 23 | 1 | 26 | 5 |

Raw format requires unfenced, parseable source or a JSON object of source strings. A valid JSON object can still name the wrong files. Structural and behavioral checks allow one Markdown fence to be removed. Exact maps include source newlines.

The restricted evaluator reports unsupported code separately and leaves it in the denominator. For example, the base used a `try` block on `dev1-fix-11` that may work in ordinary Python. The judge does not support that construct. The small three-task gap between the base and step 10 should be interpreted with that limitation.

### Where to focus

- **File boundaries.** Step 100 lost 11 of the base's 13 multi-file passes and gained none. It returned the wrong set of filenames on 12 tasks. In `dev1-multi-01` it included the second filename and source inside the first string. In `dev1-multi-17` it put the column function in the row file. A parser accepting JSON would miss both errors.
- **Boundary values.** Step 10 missed a zero quantity in `dev1-fix-23` and returned a padded minute count instead of a clock in `dev1-gen-11`. Step 100 rejected Saturday as a weekend day in `dev1-fix-02` and only removed adjacent duplicates in `dev1-fix-15`.
- **Common failures.** The highest point reached during a walk differs from the final position. Every candidate missed `dev1-gen-15`. All six also failed the stop-at-first-zero requirement in `dev1-gen-17`.
- **Late checkpoints.** Steps 90 and 100 produced identical raw text on 99/100 cases. The only difference was `dev1-multi-18`, where both returned invalid JSON. Their passing case sets were identical.

### Performance on the RTX 4080 SUPER

| Candidate | Output tokens | Generation s | Tokens/s | Median ms | Median first token ms | Peak reserved GiB |
|---|---:|---:|---:|---:|---:|---:|
| Base | 3069 | 71.70 | 42.80 | 630 | 43 | 5.47 |
| Step 10 | 2685 | 129.94 | 20.66 | 1117 | 56 | 5.57 |
| Step 30 | 2563 | 126.55 | 20.25 | 1057 | 57 | 5.57 |
| Step 50 | 2574 | 128.25 | 20.07 | 1081 | 58 | 5.57 |
| Step 90 | 2563 | 131.29 | 19.52 | 1060 | 59 | 5.57 |
| Step 100 | 2566 | 123.69 | 20.75 | 1054 | 56 | 5.57 |

The worker loaded the foundation once and switched adapters without merging. The run used greedy decoding, a 4,096-token context and a 1,024-token output limit. Throughput divides output tokens by summed generation time. One fixed ordering, a cold base, shorter adapter answers and background GPU activity can all affect timings. No repeated, randomized latency comparison was performed.

## Original eight-case pilot

A fresh CLI run produced 48/48 EOS responses. Every candidate passed 3/4 behavioral tasks and 4/4 structure checks. All failed the ASCII digit requirement. The base had 3/8 raw format passes and 2/4 exact changes. Each adapter had 8/8 and 3/4 respectively. These eight prompts are separate from the 100 development cases.

## Follow-up on file boundaries

After inspecting the main results, we changed only the system message for the same 20 multi-file tasks. [The new instruction](../../scripts/plex_p7_benchmark.py) asks for one key per changed file, no embedded filenames or unrelated source, and exactly one trailing newline. No filenames, expected values or file counts were supplied by the scorer. All 120 responses reached EOS.

Each arrow compares the original 20-task slice with the new prompt for that same candidate. The gains and losses compare functional pass sets within each row.

| Candidate | Functional /20 | Gained / lost | Raw maps /20 | Exact /20 | Wrong file set | Generation s |
|---|---:|---:|---:|---:|---:|---:|
| Base | 13 → 16 | 3 / 0 | 6 → 18 | 2 → 2 | 4 → 2 | 23.2 → 17.6 |
| Step 10 | 11 → 12 | 4 / 3 | 20 → 17 | 2 → 1 | 5 → 1 | 45.6 → 41.5 |
| Step 30 | 2 → 8 | 6 / 0 | 18 → 18 | 1 → 0 | 12 → 6 | 45.8 → 38.2 |
| Step 50 | 3 → 8 | 5 / 0 | 18 → 18 | 1 → 0 | 11 → 7 | 43.7 → 36.7 |
| Step 90 | 2 → 8 | 6 / 0 | 18 → 18 | 1 → 0 | 12 → 7 | 46.2 → 38.0 |
| Step 100 | 2 → 8 | 6 / 0 | 18 → 18 | 1 → 0 | 12 → 7 | 42.7 → 39.2 |

The base gained `multi-02`, `multi-03` and `multi-19` without losing an earlier pass. At step 10, four gains masked three losses. Step 100 recovered six cases but still failed 12. Because the change was designed on these prompts, keep it opt-in until evaluated on independently reviewed examples.

**The exact-match gap is actionable.** For the base, 16 maps passed the new functional checks while only two matched exactly. On inspection all 16 matched the expected sources after removing one optional outer fence and ignoring trailing LF counts in each decoded source. Extra blank lines were common. This exploratory check does not alter the exact scores. Test newline preservation from the supplied file separately from training the model to select files.

## Decision for the next training run

1. Preserve the baseline and all ten saved checkpoints. Do not resume step 100 on the same 20 examples. Training loss was already near zero and the late responses changed little.
2. Prepare fresh, provenance-reviewed examples with a mixture of one and two changed files, unchanged neighboring files, negative and zero boundaries, and ordinary coding work. Keep the evaluation prompts, reference sources and close task families out. Use [the check-data command](../../docs/PLEX-P7-EVALUATION.md#before-preparing-the-next-run) before any GPU work.
3. Freeze a separate review set and predeclare the schedule and stopping rules. Include earlier checkpoints in the next experiment. Compare the base, a prompt-only control and the new adapter under matched settings. Review per-task regressions and cost before considering an opt-in release. No new training is authorized by this report.

## Evidence

The reviewed local training report records 100 optimizer steps on 20 training and 4 dev rows, a final step loss of 0.0000082121 and a mean final dev loss near 0.031253. The five evaluated adapter weight digests match the #239 ledger. The [suite module](../../scripts/plex_p7_suite.py) records the base experiment's data, adapter and configuration hashes. Development cases are original synthetic work for #240. Their references and supplied buggy functions were tested, but independent review and semantic contamination review are pending.

| Run | Inference revision | Scorer revision | Raw JSONL SHA-256 |
|---|---|---|---|
| Pilot | `14a0ea90728d` | `4be61c35dc8b` | `b7bbfad8bb3008f3f591a8a266dc115856817d7cb93d2ac2db34fa47ef5fd0d5` |
| Development | `7c1aae9facc6` | `fa691576ec3a` | `4c13823d4119157759098caf665262024418192946e21827d4535351b182c7e7` |
| File-map probe | `547f3cb1d8c5` | `547f3cb1d8c5` | `b731e1675ddd19e85da1666bc215e56225f85b922fe71df1b913ff9a5eedae58` |

Raw responses, local paths, checkpoints and private HTML reviews are excluded from the PR. See [the runbook](../../docs/PLEX-P7-EVALUATION.md) for reproduction, scoring rules and restrictions.
