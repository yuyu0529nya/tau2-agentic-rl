# Tau2 Airline Key Evaluation Artifacts

This directory is a compact GitHub backup of the raw evidence behind the headline tau2 airline
results. It intentionally includes evaluation JSONL files and master logs, but excludes trained
adapters, model weights, rollout-training JSONL files, vLLM server logs, caches, and virtualenvs.

## Bundle

```text
tau2-key-eval-artifacts-20260706.tgz
```

SHA256:

```text
430a7b637763ffcc795873f0ac9ad68f8e37fa6bf1375a065fde0a2c0616905f
```

Size: 31 MB compressed.

## Included runs

- `grpo_seeds_0705`: 3 independent LATA training-seed replicates.
- `nail_down_0705`: 10-trial headline confirmation.
- `grpo_lata_deep_0705`: extended LATA training saturation run.
- `grpo_td_0705`: turn-discount versus LATA comparison.
- `grpo_from_mega_0704`: GRPO from the mega teacher-distilled checkpoint.
- `grpo_from_sft_0703c`: GRPO from the 114-trajectory e9 teacher-distilled checkpoint.
- `abl_4way_dual_0701`: GRPO-from-base null/control run.
- `distill_sft_0702`, `distill_sft_0702_ext`, `distill_mega_0704`: distillation eval runs.

## Inspect

```bash
tar -tzf artifacts/tau2-airline/tau2-key-eval-artifacts-20260706.tgz
```

## Recompute

The extracted files preserve their original remote paths under `outputs/...`. For example:

```bash
tar -xzf artifacts/tau2-airline/tau2-key-eval-artifacts-20260706.tgz -C /tmp/tau2-artifacts
python3 scripts/grpo/tau2_eval_analyze.py \
  /tmp/tau2-artifacts/outputs/grpo_seeds_0705/base_eval.jsonl \
  init=/tmp/tau2-artifacts/outputs/grpo_seeds_0705/init_eval.jsonl \
  lataonly_s101=/tmp/tau2-artifacts/outputs/grpo_seeds_0705/lataonly_s101_eval_final.jsonl \
  lataonly_s202=/tmp/tau2-artifacts/outputs/grpo_seeds_0705/lataonly_s202_eval_final.jsonl \
  lataonly_s303=/tmp/tau2-artifacts/outputs/grpo_seeds_0705/lataonly_s303_eval_final.jsonl
```

