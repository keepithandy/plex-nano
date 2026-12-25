# Baseline 001 — owner-reported local runs

Original runner revision: b970fb662bd8e88a14ae1835b2ccb5fd5ebb0fc8
Dataset SHA256: aafc236d5e8be5d93ec42ac404496d8963d048e60a5df42b6dc55b501363c814
Model: Qwen/Qwen2.5-Coder-7B-Instruct
Model revision: c03e6d358207e414f1eca0bb1891e29f1db0e242
GPU: RTX 4080 SUPER; NF4 double quant / BF16; context 4096; output 1024.
Load: 11.5017 seconds. Peak reserved: 5874122752 bytes.
Original raw JSONL remains on owner's machine; this is a transcription of reported results, not the raw artifact.

| ID | Original score | Refined format | Refined structural | Manual correctness |
|---|---|---|---|---|
| gen-01 | pending | fail | pending | correct |
| gen-02 | pending | fail | pending | correct |
| fix-01 | pending | pass | pending | correct |
| fix-02 | pending | fail | pending | incorrect |
| edit-01 | pass | pass | pass | correct |
| edit-02 | pass | pass | pass | correct |
| multi-01 | fail | fail | pass | correct |
| multi-02 | fail | fail | pass | correct |

Refined run reported after commit 9aef9d5. All eight completed. Manual review is not execution evidence. ASCII digit bug: isdigit accepts non-ASCII digits. Structural equivalence is not functional correctness. No training or foundation selection authorized by these results.
