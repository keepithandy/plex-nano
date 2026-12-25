# PLEX-UNIFY-01.1 — Historical verification receipt
2026-12-25. Owner supplied terminal output after fast-forward to b17952e. Command: python3 -I -S scripts/plex_m12_history_inventory.py in existing WSL clone. Evidence is owner-reported execution, not independently rerun by assistant.

Result: verified-owner-authored-tokenizer-ready.
Manifest SHA256: 4bb5742df59f0c56aaac34fc3129012b4617acf7d86a1804e47c5aa69e541a07 (matches historical receipt and design).
Train: 120 records, 26 groups, CSS42 HTML42 JS36. Validation: 24 records, 6 groups, CSS8 HTML8 JS8. Both requestAnswerFormat true. JS total 44. Previous P2 validation excluded 72.
All flags false: independentM12DevelopmentEstablished, m12NewOwnerCorpusPrepared, m12ReuseRightsEstablished, m12TrainingAuthorized, modelWeightsLoaded, sealedFinalHoldoutAccessed, trainingPerformed.
Prior scope: local Plex 600M dataset preparation/tokenizer evaluation only. Task: request-answer code generation, not exact source copying.

Historical verifier gate satisfied by owner receipt; original verifier checks source approval and candidate bytes, reconstruction, split digests and grouping. No new rights for P7 or optimizer admission. Semantic contamination, exhaustive historical commit inventory and local model checkpoint reconciliation remain open. No runtime changes, training or merge. Next approval: PLEX-UNIFY-01.2 — Shared Manifest Schema & Identity Validation.
