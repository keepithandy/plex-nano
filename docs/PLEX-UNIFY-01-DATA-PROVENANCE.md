# PLEX-UNIFY-01.0.8 — Historical dataset provenance and evaluation reconciliation
2026-12-25 | PR #239 | Read-only audit and documentation; no training admission.

## Evidence
Inspected actual prepared JSONL records via GitHub, not merely historical summary:
- training/pretraining/plex600-owner-authored-pilot-v1/train.jsonl blob b2adb71d983d4adf48732d445950662ac9da26cd: 120 records, 120 unique IDs, 26 split groups, CSS42 HTML42 JS36.
- validation.jsonl blob b540f088f10c857416eba4d53f4f9c22179f1acb: 24 records, 24 unique IDs, 6 split groups, CSS8 HTML8 JS8.
- Cross-split intersections: recordId 0, declared contentSha256 0, splitGroupId 0. This compares parsed fields, not independently recomputed content digests or semantic similarity.
- manifest.json blob b4058f83e622b8421eaaa289363257347e26aca7 declares train SHA256 7de74845afc1373c2c2fdf8ead3782e753fa06f55fba8eb4fdf2cc1851b3c7c9 and validation SHA256 b5226d176fc8ea588115045cfb8c06170f6443b756264d490bb27dd3a20c84bd.
- license notice blob 2bfdedad413bb2a56937ebfdbf5ee16e09fb81ac explicitly limits approval to local 600M preparation/evaluation, no public license or optimizer authorization.
- verifier training/src/plex_training/plex600_owner_pilot.py blob e2715a8de234f1f70e81d1e06ba6eafbef5cf2e2 reconstructs original approved train records, checks source approvals and hashes, excludes original validation, verifies split assignment. Not executed in this audit.

## Lineage
Original code-pairs: 36 total, 24 selected, 12 excluded. Request-following: 180 total, 120 selected, 60 excluded. Selected 144 subsequently partitioned 120/24. Thus 216 original records = 120 potential candidates + 24 protected internal validation + 72 excluded historical evaluation. Zero records newly authorized for P7. No external source text per manifest. Original source approvals still require independent byte-level verification.

## Evaluation reconciliation
P7 pilot benchmarks/p7/pilot.json blob fa3be49c96094c58144c6f7a69e5c3f1750ea4a7: eight Python tasks (2 generation, 2 bugfix, 2 edit, 2 multifile). Historical web-language corpus differs in language/task scope; this is not proof of no semantic overlap. Pilot is development evidence, not sealed holdout. Preserve old Nano 36-task gate and 600M 33-case scorecard as historical diagnostics; do not combine their denominators with P7 or credit deterministic editor output to model. M12 proposed 256/64/64 source-copy split is not a collected corpus. See docs/PLEX_M12_A_DATA_ADMISSION.md blob 5478ae4db04dd82fbeb43ce5bffe10acabd38d5a. Reuse disjoint identifier/source/prompt group rules, adapt tokenization to native Qwen, and add independent functional correctness, exact edit, format, EOS and retention metrics. Freeze new evaluation fixtures before training; keep public benchmark answers out of training.

## Admission gates (proposed)
1. Explicit owner rights approval for exact 120 candidate records and P7 local adaptation scope.
2. Run original verifier; recompute bytes/content hashes, compare original approvals; preserve original files.
3. Audit exact and near-duplicate prompts/solutions, source families and identifiers against P7 training and development fixtures and protected evaluation commitments without opening sealed holdout.
4. Convert approved candidates to Qwen chat format with lineage IDs, no silent truncation, assistant-only supervision; review token lengths and syntax without executing untrusted code.
5. Record new dataset manifest and independent review; separate approval for optimizer execution. Evaluate existing step-100 adapter versus base before additional training.

## Status
Parsed-record cross-split checks complete; rights scope reconciled. Full verifier execution, semantic overlap checks, original source byte verification, local checkpoint verification and exhaustive history remain pending. No dataset changed, no GPU work, no training, no merge. Next: PLEX-UNIFY-01.0.9 — Historical Evidence Closeout & Unified Infrastructure Plan.
