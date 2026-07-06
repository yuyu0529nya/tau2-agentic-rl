# Artifact Manifest

This repository keeps trained adapters, rollout JSONL files, and large run logs out of git.
The table below records the raw artifacts used for the headline tau2 airline results.

## Remote artifact root

Remote machine:

```text
yujuntao@10.2.157.44:/data/yujuntao/yuyu
```

## GitHub artifact backup

Key evaluation JSONL files and master logs are backed up in:

```text
artifacts/tau2-airline/tau2-key-eval-artifacts-20260706.tgz
```

SHA256:

```text
430a7b637763ffcc795873f0ac9ad68f8e37fa6bf1375a065fde0a2c0616905f
```

This compact bundle includes raw evaluation evidence only. Trained adapters, model weights,
training rollout JSONL files, vLLM server logs, caches, and virtualenvs remain excluded from git.

## 2026-07-05/06 training-seed robustness run

Run directory:

```text
outputs/grpo_seeds_0705/
```

Completion marker:

```text
GRPO_ABLATION ALLDONE 2026-07-06 02:12:28 CST
ABLATION_ANALYSIS_DONE 2026-07-06 02:12:29 CST
```

Summary metrics, recomputed from the run's evaluation JSONL files:

| checkpoint | pass^1 | delta vs base | paired bootstrap CI |
|---|---:|---:|---|
| base | 0.180 | - | - |
| SFT init | 0.350 | +0.170 | [+0.030, +0.320] |
| LATA seed 101 | 0.520 | +0.340 | [+0.170, +0.510] |
| LATA seed 202 | 0.550 | +0.370 | [+0.200, +0.540] |
| LATA seed 303 | 0.490 | +0.310 | [+0.170, +0.460] |

Per-iteration curves:

| replicate | iter 1 | iter 2 | iter 3 |
|---|---:|---:|---:|
| seed 101 | 0.510 | 0.530 | 0.520 |
| seed 202 | 0.430 | 0.520 | 0.550 |
| seed 303 | 0.520 | 0.430 | 0.490 |

Raw artifact checksums:

| remote path | size | SHA256 |
|---|---:|---|
| `outputs/grpo_seeds_0705/master.log` | 18,099,262 | `c6a7783e0c372c89223babf95cf7186617766f5a38da7b917585336fc4d1a4d8` |
| `logs/grpo_seeds_0705.log` | 18,099,262 | `c6a7783e0c372c89223babf95cf7186617766f5a38da7b917585336fc4d1a4d8` |
| `outputs/grpo_seeds_0705/lataonly_s101_eval_final.jsonl` | 2,894,493 | `28a23d3584f74b5ed10ce866b73ed432e32edfe6ff17c117df6c388140123fc3` |
| `outputs/grpo_seeds_0705/lataonly_s202_eval_final.jsonl` | 2,579,941 | `6e832406fa09fd0936a76bce0adec998aa7e60080c0f34c610fcb13283cdbbdc` |
| `outputs/grpo_seeds_0705/lataonly_s303_eval_final.jsonl` | 3,401,579 | `f7c0540b0899046eba0ffe3b8620d395441133641b37659a70885f553d42a617` |

## Related report sections

- `reports/airline_distill_grpo.md`: section "Training-seed robustness (3 independent replicates)"
- `reports/RESUME_BULLETS.md`: Chinese and English project bullets
