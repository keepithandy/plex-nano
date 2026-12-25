# PLEX-UNIFY-01.0.7 — Historical source compatibility audit
Date: 2026-12-25. Owner approved documentation and audit only. PR #239; no merge, training, checkpoint mutation or dataset admission.

## Evidence
Static inspection of existing branch files; blob IDs identify inspected versions:
- scripts/plex_m12_history_inventory.py — 286abbf345c6a408c20027d154b1bc4b771f2f11
- training/src/plex_training/checkpoint.py — 9c3fa275a23859d8537f57ec4e61548ef214c0f3
- training/src/plex_training/plex600.py — 9730f82cd0beb5cb1e06c1e095fab3953c358d56
- scripts/plex_p7_worker.py — 083a06a01bb881ae50e62b3ea2610dcd882710db
- scripts/plex_p7_benchmark.py — bf706a325c1ae15aacfeb3b1c13b50fcd7b0a93e

Historical references: [dataset pipeline](DATASET-PIPELINE.md), [600M architecture](PLEX-600M-ARCHITECTURE-REVIEW.md), [historical corpus survey](PLEX_M12_A_HISTORICAL_SOURCE_SURVEY.md), [P7 ledger](PLEX-P7-EXECUTION-LEDGER.md).

## Compatibility decisions (proposed, not implementation)
| Component | Source observation | Transfer contract |
|---|---|---|
| Historical corpus | Inventory calls original verifier and asserts 120 train, 24 validation, 72 excluded prior evaluation rows; Request/Answer text | Preserve verifier; new explicit rights approval, stable IDs, source hashes and grouped split before converting train candidates into native Qwen chat records. Never promote validation or excluded rows. |
| Nano checkpoint | Format v1, family plex-from-scratch, strict ModelConfig/state_dict loading, weights_only=True, optimizer/RNG metadata | Share provenance concepts only; no conversion of tensors or optimizer state to PEFT. |
| 600M architecture | 24 layers, width 1280, 20 query/5 KV heads, vocabulary 32768, context 1024 | Preserve independent research implementation. No tensor copying into Qwen. |
| P7 adapter | Worker checks model/revision, step, LoRA type/rank, paired safetensors and computes SHA256; loads local-only, freezes parameters | Keep base-only default; extend provenance with dataset identity and expected digest verification. Computed digest alone is not comparison to trusted manifest. |
| P7 benchmark | Eight-case pilot, EOS gating, exact/JSON and AST scores; no generated-code execution | Preserve pilot; add separate empty-EOS, byte-exact preservation, unseen identifier and source perturbation probes; functional scoring requires isolated evaluator. AST equivalence is not correctness. |

## Historical evidence and restrictions
Nano 27.6M and Plex 600.4M are scratch-trained research tracks; P7 is Qwen2.5-Coder-7B-Instruct at c03e6d358207e414f1eca0bb1891e29f1db0e242. Prior failed generalization and immediate EOS experiments motivate regression probes, not teacher-generated labels. Historical corpus counts: train JS36/HTML42/CSS42; validation 8 each. Prior permission was local 600M dataset preparation/tokenizer testing, not P7 training. Do not import prior benchmark answers. Keep raw and normalized scoring separate. No direct weight merge or distillation authorized.

## Next gates
1. Complete commit/file inventory and reconcile historical research index against actual source.
2. Inspect historical training rows and rights evidence without opening sealed holdout; run existing read-only inventory locally if needed.
3. Verify local checkpoint hashes and raw evaluation evidence with owner; do not upload weights.
4. Define shared manifest and model-specific adapters; preserve legacy interfaces.
5. Compare pinned base and step-100 adapter on identical independent tasks before further training; retain outstanding functional evaluator gate.
6. Only after rights and split approval, propose a controlled web-language adapter experiment.

## Status
Partial source-level review and documentation; not exhaustive repository audit. No tests, GPU runs, local checkpoint inspection, dataset admission or training performed. No runtime code changed. Existing P7 execution ledger remains authoritative for training status. Next: PLEX-UNIFY-01.0.8 — Historical Dataset Provenance & Evaluation Reconciliation.
