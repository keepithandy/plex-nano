# Plex 7B experiment 002 data review

**Prepared for a controlled experiment. No training run or model promotion.** This is a synthetic Python dataset for the separate Qwen2.5-Coder-7B-Instruct adapter track. It leaves experiment 001, the Nano baseline and the sealed project holdout untouched.

The [first comparison](../benchmarks/p7/development-001-results.md) recorded 86/100 base passes and 72/100 at step 100. The late adapter got the filename set wrong on 12 of 20 multi-file requests. The evidence motivates testing file selection and separation. It does not isolate the cause of regression.

## Frozen inputs

| Split | Generation | Repair | Scoped edit | Change one file | Change two files | Rows | Tokens incl. template |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 80 | 40 | 40 | 80 | 40 | 280 | 48,449 |
| Dev loss | 10 | 5 | 5 | 10 | 5 | 35 | 5,670 |
| Separate review | 10 | 5 | 5 | 10 | 5 | 35 | 5,541 |

- [Training and dev](../training/p7/expanded-002.json) SHA-256 `6d1a0e71b0ed8afd9860d2dc296ba11377ddb0dcf21456df3102a890c7d07310`
- [Review cases](../benchmarks/p7/review-002.json) SHA-256 `347ed5a0faeb5fcac6fe2bb0c476a62143bd03e3492372fd91442f18294a1bda`

Only the first file is trainer input. The review file uses the P7 functional evaluator schema and has no training rows. It is a public diagnostic with visible answers. The experiment 001 comparison identities and CLI suite choices remain unchanged.

Codex authored the [operations, defects and expected values](../scripts/plex_p7_tasks_002.py) for this project. No third-party dataset, user code, downloaded examples or model responses were ingested. The [builder](../scripts/plex_p7_prepare_002.py) renders the examples deterministically. The earlier 24-row candidate was screened separately and excluded as an input.

## Semantic review

I compared the intended operation, failure condition and output contract with the eight public pilot and 100 public development tasks. I also checked the prior training material and the earlier draft. The review was performed by the author, with no independent reviewer. Decisions included the following.

| Potential overlap | Decision |
|---|---|
| Draft tile count vs. whole hours, draft area vs. operator replacement | Excluded. Changing the units or operands leaves the core computation too close. |
| Draft square, flatten, initials and sorted keys | Dropped because similar material appeared in experiment 001. Replaced a proposed comment-prefix removal exercise with heading depth to avoid repeating the earlier prefix operation. |
| Draft midpoint, fractional part and transpose | Retained the concepts with new contracts or implementations and handwritten tests. These are related to the draft and should never be evaluated as independent of it. |
| File-map tasks vs. public literal, separator and threshold changes | Retained the JSON interface. New requests repair functions with different input/output rules, including two distinct operations in a paired edit. Both scalar and batch functions occur equally often for each training file count. |
| Missing fields vs. public list difference | Both can use a filtered comprehension. The new task asks which dictionaries lack one key, with explicit null and zero cases. The public task asks about element membership in a second list. The operand roles differ. |
| Sliding windows vs. adjacent differences and earlier chunks | Retained full overlapping windows and their sums for arbitrary positive widths. No consecutive subtraction or disjoint chunk target. |
| Dev path-prefix tasks vs. train text prefixes | Replaced the dev pair with game completion and deuce to avoid related prefix reasoning across splits. |

Each related pair of operations stays in a single split, including all neighboring file contexts. Training covers geometry, records, text, numeric work and sequences. Dev uses binary conversion, graph adjacency, clock hands, keypad input and tennis scoring. Review uses timesheets, grouped strings, votes, RGB and search-tree routing. Shared Python primitives, repeated templates and domain similarities remain. The 280 training rows represent **80 operations in 40 paired families**, with repeated renderings and reused test vectors. Do not count them as 280 independent algorithms. A separate review score would still measure transfer within this synthetic format.

## Verification

- The trainer's public input guard passed. The builder also checks normalized prompts, target uniqueness, and cross-split assignments and returns after renaming variables while preserving operand roles. These tests cannot rule out all semantic equivalents. No identical answer AST was found against seed, expanded-001 or the earlier candidate, including individual mapped files.
- Ubuntu's isolated P7 judge verified 400 reference functions across 350 cases, with 1,248 typed vector checks including batch calls. Each of 300 defective target functions produced a wrong answer on at least one vector. Reference checks include exact source or map comparison where applicable. The regression tests separately check requested filenames against the supplied context and preserve signatures.
- The cached tokenizer at trainer revision `c03e6d358207e414f1eca0bb1891e29f1db0e242` accepted every example with the trainer's chat boundary and loss mask. Maximum train, dev and review lengths were 408, 359 and 310 tokens. The trainer limit is 1,024. All 69 P7 unit tests passed in Ubuntu.

Reproduce from the checkout with the existing Ubuntu environment. These commands do not load foundation weights or invoke an optimizer.

```bash
~/plex-7b/.venv-p7/bin/python -B scripts/plex_p7_prepare_002.py --judge --tokens
python3 -B -S scripts/plex_p7_train.py --check-data --dataset training/p7/expanded-002.json
~/plex-7b/.venv-p7/bin/python -B -m unittest discover -s scripts -p 'test_plex_p7_*.py'
```

For a standard-library-only rebuild comparison, omit both flags from the first command. Use `--write` only to recreate missing outputs. The tests pin both files.

The [proposed experiment 002 training plan](PLEX-P7-002-TRAINING-PLAN.md) specifies checkpoint targets, stopping rules and matched comparisons. Training authorization remains separate. This review measures data quality only.
