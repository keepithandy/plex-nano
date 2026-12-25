# PLEX-UNIFY-01.0.9 — Historical evidence closeout and unified infrastructure plan
2026-12-25 | Draft PR #239 | Planning only.

## Evidence reconciliation
Read [source audit](PLEX-UNIFY-01-HISTORICAL-AUDIT.md) (commit 3676d90), [data provenance](PLEX-UNIFY-01-DATA-PROVENANCE.md) (de578cd), and [P7 execution ledger](PLEX-P7-EXECUTION-LEDGER.md) blob a20dc011cbbac55c190fb0f6bdda2d8af1f4ef16. Targeted historical review is documented; exhaustive commit inventory, original byte-level verifier execution, semantic contamination and local checkpoint reconciliation remain open, not waived.
- Nano 27,566,080 and 600M 600,372,480 scratch parameters: preserve architecture, tokenizer, checkpoints, CLI and historical negative results.
- P7 pinned Qwen revision c03e6d358207e414f1eca0bb1891e29f1db0e242: primary experimental assistant, not final foundation selection.
- Historical corpus: 120 potential train candidates, 24 protected internal validation, 72 excluded historical evaluation; zero new P7 permissions. Parsed split intersections zero; not independent byte verification.
- P7 step 100 owner-reported adapter SHA256 309beb9ca1b2c398d070ce35727481b7f697aaed3928a3e8d12818f182b19c9f. Ledger records 16/16 CPU adapter tests, live GPU load and zero trainable parameters; not reproduced here. Correct single response by inspection is not benchmark evidence.
- Existing P7 comparative runner is already committed, four mock tests pending owner execution. Reuse it rather than duplicate. Step 100 training loss near zero and dev plateau suggest memorization risk, not proven improvement.

## Proposed architecture
Shared dependency-light provenance, admission and evaluation contracts; model-specific backends for Nano, 600M, Qwen base and PEFT adapters. No shared tensor format, tokenizer, optimizer or forced migration. Preserve existing paths and CLI. Proposed new namespace training/src/plex_training/unified/ only after source/dependency review; P7 scripts may consume portable JSON contracts without importing scratch training runtime.

Manifest v1: schema version, model family, base model/revision, tokenizer identity, checkpoint step and expected SHA256, dataset manifest hash, source revision, training settings, environment, evidence status. Scratch checkpoints retain native formats; adapter validation compares actual bytes to separately trusted expected digest. Missing evidence fails closed for admission, not silently repaired. Do not store local absolute paths in public receipts.

Dataset contract: stable lineage ID, source revision/hash, rights scope, split/group IDs, prompt/target hashes, language/task, tokenizer-specific length audit. Preserve originals. No evaluation answers in training, no automatic validation promotion. New rights and optimizer approvals separate. Audit exact/near duplicate and grouped contamination; do not open sealed holdout.

Evaluation contract: immutable suite revision/hash, model identity, prompt/template and generation budget, raw output, stop reason, latency, memory, scorer version and independent metrics (functional correctness, exact preservation, format, EOS, source conditioning). Distinguish not-run, failed and passed. Compare base and checkpoints 10/30/50/90/100 under identical conditions. Functional execution only through separately verified fail-closed isolation. Public benchmark results require matching official harness/version/settings; no inferred rank.

## Implementation gates (proposed)
UNIFY-01.1 historical evidence verification: run original read-only verifier, reconcile source approvals and archive inventory; owner provides local receipts only, not weights.
UNIFY-01.2 shared manifest and identity contract: schemas, fixture tests, expected hash checks, backwards compatibility.
UNIFY-01.3 dataset admission and conversion: rights approval, contamination checks, Qwen chat formatting and assistant-only labels, token length and syntax review.
UNIFY-01.4 unified evaluation adapters: reuse P7 comparative runner, historical diagnostic metrics, independent fixtures and isolated functional evaluator.
UNIFY-01.5 baseline evidence: finish existing P7 comparative gate and evaluate base/checkpoints before new optimizer work.
UNIFY-01.6 controlled historical-data experiment: only with separately approved dataset hash, starting adapter, schedule and retention gates.
UNIFY-01.7 leaderboard readiness: reproducible public benchmark harness and report, no claimed rank before results.
These are proposed refinements of the earlier umbrella plan, not authorization to implement or replace master roadmap. Keep existing P7 execution ledger authoritative; immediate existing P7 task remains comparative CPU regression then resident GPU switching. No competing optimizer run.

## Acceptance and limitations
Documentation closeout only. No tests executed, no training, no checkpoint mutation, no dataset admission, no merge. Historical audit remains qualified by outstanding verification. Next proposed UNIFY approval: PLEX-UNIFY-01.1 — Historical Evidence Verification & Shared Manifest Design; coordinate with existing approved P7-TRAIN-01.6.3 rather than interrupt it.
