# P7-01 — Foundation research and benchmark baseline
Date: 2026-12-24. Owner approved research. Status: published evidence collected; local execution pending. No training or foundation selection authorized here.

## Scope
Plex 7B is the proposed primary product track, using an open-weight foundation. Preserve Nano (27.6M) and 600M scratch research, checkpoints, and existing roadmap. Existing raw M11 results (0/20 correct edits, 33/33 empty EOS per Phase 2 prompt format) are not comparable with public coding benchmarks. Keep deterministic editor results separate from model outputs.

## Published comparison
Source: https://huggingface.co/ByteDance-Seed/Seed-Coder-8B-Instruct/blob/782290842bc3fb0c03318d6c9f3be464b665f429/README.md
Publisher-reported percentages, not Plex measurements; single source table, no independent replication. LiveCodeBench window Oct 2024–Feb 2025. No claim this is an exhaustive 2026 market survey.

| Model | HumanEval | MBPP | BigCodeBench hard | LiveCodeBench |
|---|---:|---:|---:|---:|
| Qwen2.5-Coder-7B-Instruct | 88.4 | 83.5 | 20.3 | 17.3 |
| Seed-Coder-8B-Instruct | 84.8 | 85.2 | 26.4 | 24.7 |
| Qwen3-8B | 84.8 | 77.0 | 23.0 | 23.5 |
| OpenCoder-8B-Instruct | 83.5 | 79.1 | 18.9 | 17.1 |
| DeepSeek-Coder-6.7B-Instruct | 74.4 | 74.9 | 15.5 | 9.6 |

Primary exact-class baseline: Qwen2.5-Coder-7B-Instruct (Apache-2.0 per https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct). Seed-Coder-8B-Instruct (MIT per cited card) and Qwen3-8B are challengers if owner permits 8B; not selected. DeepSeek 6.7B is a historical control with model-specific license review required: https://huggingface.co/deepseek-ai/deepseek-coder-6.7b-instruct. OpenCoder is an additional comparator pending license and runtime verification. Compare newer candidates before freezing shortlist. Review exact weight and tokenizer licenses, redistribution, attribution and notices at pinned revisions; repository MIT does not override upstream terms.

## Local evaluation contract
Target Windows/WSL2 RTX 4080 SUPER 16 GB. 7B raw weight estimates: BF16 14 GB, 4-bit 3.5 GB before quantization metadata, KV cache and runtime overhead. Actual peak VRAM unknown. Start inference-only at 4-bit, 4096 context, 1024 maximum generated tokens, greedy decoding, model-native chat templates. Pin model revision, tokenizer, runtime, quantization method, dataset revision, prompt hash and environment. Compare identical tasks and output budgets; report reasoning tokens and truncations; separate unquantized results if feasible. No remote model code without review.

Proposed fixed suite: 33 existing Phase 2 cases as legacy development probes, plus 100 newly authored disjoint tasks: 25 generation, 30 bug fixes, 25 bounded edits, 20 multi-file changes. Include Python, JS/TS, HTML/CSS, and GDScript. Freeze fixtures and hidden tests before inference; reserve final holdout separate from tuning. Evaluate public HumanEval+/MBPP+ and a pinned recent LiveCodeBench subset independently. No benchmark training leakage. Run generated code only in isolated disposable environment without network, secrets or host write access, with time and memory limits.

Record per case model ID/revision, prompt and output, test outcome, patch application, collateral edits, EOS/empty output, latency, tokens/s, peak VRAM and failure category. Report denominators, pass@1, exact edits, test pass rate and refusal accuracy separately. No built-in editor credit for raw model. Repeat timing runs after warmup. Failed/OOM cases stay in denominator.

Proposed selection weighting (not owner-approved): 40% functional tests, 25% edit fidelity, 20% multi-file success, 10% instruction/refusal correctness, 5% runtime efficiency. License and 16 GB feasibility are hard gates. No selection based solely on public leaderboard.

## Remaining gates
- Refresh candidate survey for newer 6–8B models and verify exact licenses/revisions.
- Implement and validate runner and frozen fixtures; execute actual GPU comparisons.
- Publish raw results and reproduce winning candidate before P7-02.
- No weights downloaded, training launched, local GPU accessed, or benchmark execution claimed in this report.
