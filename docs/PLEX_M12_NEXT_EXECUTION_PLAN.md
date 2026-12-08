# Plex M12 — Next Execution Plan

**Status:** planning and read-only evidence only. **Training remains paused and is not authorized by this document.**

This plan reconciles the current repository state with the next work required. It deliberately does not repeat M12-A implementation that is already merged.

## Current verified repository state

- Default branch: `master`.
- Current reviewed base: `8e833ed24040c175510aa5c9180897c28569eb4e` (M12-A source-conditioning diagnostic merge).
- PR #235 is the active draft. The base remains unchanged as of the December 7 reconciliation.
- M12-A implementation is present:
  - `scripts/plex_m12_data_audit.py` and its synthetic-only smoke tests.
  - `scripts/plex_m12_history_inventory.py` and its smoke tests.
  - `scripts/plex_m12_source_conditioning.py` and its CPU-only smoke tests.
  - `scripts/Invoke-PlexM12Conditioning.ps1`, guarded behind explicit `-Run`.
- Owner reports completing the GPU measurement; raw local receipt bytes remain unavailable to GitHub. Do not rerun or call the receipt verified until the independent audit passes.
- No approved M12 exact-copy corpus has been collected or admitted. The historical 120/24 corpus has a narrower prior permission scope and is not automatically reusable.
- The 256-train / 64-development / 64-sealed-holdout counts are a proposed specification, not existing data.
- The M12 data auditor explicitly reports that rights are not independently verified and that a structural pass is not training approval.

## Execution order

### Gate 0 — Repository and evidence baseline

1. Confirm `master` is at the reviewed commit and the working checkout is clean before implementation.
2. Run the existing Windows and Ubuntu CI/smoke suite without changing model weights or datasets.
3. Preserve the M11 checkpoint, tokenizer, original M11 reports and historical data inventory as immutable references.
4. Record any discrepancy between README, M12 roadmap and implementation status before changing claims.

**Exit evidence:** commit SHA, CI run URLs/results, and a concise list of documentation discrepancies. No model capability claim is made.

### Gate 1 — Complete the existing M12-A read-only GPU measurement

Run the already-implemented guarded diagnostic on the owner's local WSL/CUDA machine:

```powershell
.\scripts\Invoke-PlexM12Conditioning.ps1 -Run
```

The run must use the exact frozen M11 checkpoint and tokenizer identities enforced by the script. It scores eight gold-prefix contexts across the original M11 and general-console prompt formats.

Record and review:
- output directory and report/rows SHA-256 values;
- checkpoint and tokenizer SHA-256 values;
- mean fitted-vocabulary gold-token NLL by prompt/split;
- premature EOS counts under teacher forcing;
- matched score/value source-preference switches;
- explicit limitations: gold prefixes are supplied, so this is not autonomous generation.

Do not rerun into an existing output directory, alter decoding masks, change weights, or access any final holdout.

**Exit evidence:** owner-generated report reviewed and committed or attached as a provenance-bound evidence artifact. If the local checkpoint/tokenizer is missing or mismatched, stop and report unavailable.

### Gate 2 — Owner-authored exact-copy corpus admission

Only after the diagnostic is reviewed:

1. Collect new owner-authored JavaScript copy examples; do not relabel historical request/answer records as copy examples.
2. Verify source provenance and rights for every source. The existing auditor validates declarations and hashes; it does not independently establish legal rights.
3. Build the proposed 256 training / 64 development groups only if enough genuinely distinct examples exist. Do not fabricate examples or relax counts to force a pass.
4. Ensure train/development disjointness for IDs, identifier families, source templates, prompt templates and exact source hashes.
5. Keep the proposed 64-case final holdout content outside the repository and all exploratory tooling. A commitment hash alone does not prove that a holdout exists.
6. Run the M12 data auditor and frozen-tokenizer roundtrip audit on the real owner-supplied manifest. Record the exact manifest and split hashes.

**Exit evidence:** owner-reviewed provenance record, passing structure/tokenizer reports, and an explicit statement that data rights were reviewed by the owner. The audit report itself must continue to say `trainingAuthorized: false`.

### Gate 3 — Read-only starting-checkpoint and resource review

Before any optimizer update:

1. If the M9 backup is available, verify its exact checkpoint identity and compare M9 and M11 on the same admitted development cases, same tokenizer, prompt bytes and decoding policy.
2. If M9 cannot be verified, document that comparison as unavailable; do not substitute another checkpoint.
3. Estimate training memory and runtime on the RTX 4080 SUPER using the exact proposed sequence length, batch size, precision, optimizer and gradient-checkpointing configuration.
4. Freeze the candidate starting checkpoint, code revision, dataset manifest/split hashes, tokenizer hash, optimizer configuration and update/token budget.

**Exit evidence:** reproducible read-only comparison (or explicit unavailability), resource estimate and a complete proposed run receipt. No optimizer is created.

### Gate 4 — M12-B eight-update safety pilot (approval required)

This gate is **not authorized by this plan**. It may be proposed for owner approval only after Gates 1–3 pass.

The approval request must name and hash:
- exact training executable/code revision;
- exact train and development manifest/split bytes;
- exact starting checkpoint and tokenizer;
- optimizer, scheduler, precision, batch size, sequence length and seed;
- maximum of eight optimizer updates and maximum token budget;
- checkpoint output destination and backup/restore procedure;
- stop conditions and required evaluation receipts.

If approved, the pilot must measure finite loss/gradients, actual parameter movement, checkpoint reload parity and unchanged protected-holdout status. It must stop at eight updates. No automatic continuation to M12-C is permitted.

**Exit evidence:** a bounded run receipt and independent post-run verification. A successful safety pilot demonstrates pipeline integrity, not coding ability.

### Gate 5 — Separate M12-C learning decision

A 50-update learning pilot requires a new approval after M12-B evidence is reviewed. If approved, evaluate at updates 10, 25 and 50; stop on non-finite values, provenance failure, checkpoint mismatch, worsening EOS behavior or unseen-source regression. No automatic extension or holdout access.

The predeclared development gates in `PLEX_M11_FINAL_INVESTIGATION_M12_PLAN.md` remain research targets and must not be silently changed after results are observed.

## Immediate next actions

1. Run Gate 0 CI and record its result.
2. Audit the existing owner-local Gate 1 evidence using the new read-only receipt verifier; do not repeat the completed diagnostic.
3. Review the resulting report before collecting or admitting real M12 data.
4. Keep training paused until a separate, exact-scope approval is recorded.

## Non-goals and safeguards

- No model-size increase and no external pretrained model dependency.
- No M11 retraining or blind increase in update count.
- No synthetic CI fixtures admitted as training data.
- No historical validation records promoted into training.
- No final-holdout content in GitHub, CI, local exploratory runs or model-selection loops.
- No claim that teacher-forced token scores prove autonomous code generation.
- No merge to `master` or training run is implied by this planning document.

**Decision rule:** progress is measured by verified evidence and narrowly demonstrated transfer, not by commits, training loss alone, update count or the number of artifacts produced.

## December 7 reconciliation — owner-reported evidence, not yet verified

Owner-reported directory: `/home/quali/plex-nano/training/artifacts/plex600-m12-conditioning-20261208-025905-21272`.

- report.json: `4d667c562e76e5bb390bf48653d72825c6d73dfafc750e81569586834c837ca6`
- rows.jsonl: `6d4bc41f5d3ce8eaf32ccdda50983ca168bbe65c38d2667c6a92b7242c2ca48d`

After synchronizing this reviewed code, run the standard-library-only verifier:

    python3 -I -S scripts/plex_m12_evidence_audit.py --evidence-dir training/artifacts/plex600-m12-conditioning-20261208-025905-21272

This binds the exact reported byte hashes, checks frozen case identities and receipt flags, recomputes per-case and grouped metrics and preference-switch counts from saved token statistics, and prints JSON to stdout. It cannot recompute logits from weights or establish GPU execution independently; the receipt lacks raw logits. Numeric findings remain unavailable until the owner provides the output or original bytes. Never infer model learning from the teacher-forced scores.

The data audit now also rejects duplicate exact source bytes within either split, and hashes the same manifest bytes it parsed. This is not proof of semantic diversity, true provenance, or an admitted corpus.

### M12-B/C and M13 decision

Before proposing B, obtain verified receipt results, genuine owner-authored data, frozen tokenizer roundtrips, M9/M11 paired read-only evaluation (or document verified M9 unavailability), and measured memory/disk feasibility. A future worker must prove causal target-only masking (first answer label at final prompt position, terminal EOS once, prompt and padding ignored), split isolation, finite loss/gradient checks, strict eight-update ceiling and immutable original weights. No real optimizer or training entry point is added here. C requires a separate receipt and 50-update approval, evaluation at 10/25/50 and unchanged predeclared development gates: 48/64 exact+EOS, 24/32 unseen identifiers, 12/16 transfer, at most 3/64 immediate EOS. M13 is a proposal for narrow verified JavaScript edits only after genuine unseen copying transfers; keep the 600M architecture, frozen reference checkpoint, no external model, and sealed holdout. Do not promote a phase on loss alone.

### Training-free safety fixtures and dashboard

`scripts/plex_m12_training_contract.py` checks causal target placement, no control tokens in source/answer, terminal EOS, exact stage-specific 8/50-update ceilings, train-only deterministic batch-one schedules and explicit supervised-token budgets. Its tests use temporary/numeric fixtures only. This is a proposed schedule policy (distinct samples without replacement, seed supplied explicitly), not a frozen owner-approved training policy or executable worker. Actual finite gradients, parameter movement, memory and checkpoint reload parity remain unmeasured. The Windows launcher exposes `plex m12-evidence` (or `scripts/Plex-Control.ps1 m12-evidence`) to verify the existing receipt without CUDA or an optimizer.
