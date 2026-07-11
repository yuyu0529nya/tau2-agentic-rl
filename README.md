# tau2-agentic-rl — GRPO post-training for multi-turn tool-calling agents

An end-to-end **GRPO post-training system** for long-horizon, multi-turn **tool-calling agents**
on **tau2-bench airline**. The project covers the full path from baseline evaluation to
teacher-trajectory distillation, on-policy rollout collection, QLoRA updates, paired evaluation,
mechanism diagnosis, and multi-seed confirmation.

> **Part of [Yu-Agentic-RL](https://github.com/yuyu0529nya/Yu-Agentic-RL)** (the flagship overview
> + shared from-scratch GRPO trainer). This is its **hard-environment leg**; the
> *controlled-environment RL-science leg* is
> [**search-agent-rlvr**](https://github.com/yuyu0529nya/search-agent-rlvr). Runs single-node,
> **dual-GPU**: one card hosts the self-hosted user-simulator + policy rollout servers, the other
> runs the QLoRA update.

## Headline result
**Held-out pass^1: base 0.20 → teacher-distilled SFT 0.41 → GRPO 0.55**.

- **10-trial nail-down:** n=200 per checkpoint, with paired bootstrap CIs excluding 0.
- **Single-session peak:** 0.56 pass^1.
- **Training-seed robustness:** three independent GRPO replicates end at **0.49–0.55**, each
  individually significant versus both base and its SFT start.
- **Raw evidence archived:** key eval JSONL files and master logs are backed up under
  [`artifacts/tau2-airline/`](artifacts/tau2-airline/).

The core finding is a controlled stage-wise improvement story. Raw-base GRPO exposes a low-signal
region where sparse multi-turn success gives the trainer little usable contrast. Teacher-trajectory
distillation raises the policy into a learnable region; the same GRPO pipeline then turns every
tested arm into a significant win.

Full write-up: [`reports/airline_distill_grpo.md`](reports/airline_distill_grpo.md).

> Companion repo: [**search-agent-rlvr**](https://github.com/yuyu0529nya/search-agent-rlvr) — the
> controlled-environment RL-science leg (verifiable-reward retrieval agent, EM 38.7% → 49.3%,
> n=2400 p<1e-30), where the reward-optimization mechanisms and stability levers used here
> were first studied in isolation.

## The system
- **GRPO trainer for tau2:** group-relative advantage, outcome-variance gating, length-aware
  advantage, dense process reward, QLoRA updates, seeded replicates, and long-context memory fixes.
- **On-policy agent rollout stack:** policy server + self-hosted user simulator + tau2 tool
  execution, producing paired multi-trial evaluations over held-out airline tasks.
- **Teacher-distillation warm start:** successful teacher trajectories give RL a high-skill
  multi-turn write-tool policy to optimize from.
- **Render-Twice-Diff loss mask:** robust assistant-token alignment for long Qwen2.5 chat
  trajectories, with template/version checks to prevent silent training errors.

## Evaluation & Mechanistic Analysis
- **Paired `pass^k` evaluation framework** (N-trial, bootstrap CIs, McNemar) with a
  **seen/unseen split that detects train-set leakage**.
- **Controlled GRPO mechanism analysis**, each verified with ablations:
  group-reward **saturation** (no intra-group variance → no gradient), **phantom-advantage /
  reward-length coupling**, and **train↔eval regime mismatch**.
- **User-simulator evaluation methodology**: identified and quantified the user-simulator as
  the dominant source of evaluation noise on this benchmark, and built noise-controls
  (pinned-greedy user-sim, fixed seeds, paired-by-task testing) to make small effects measurable.

## Layout
- `scripts/grpo/` — the GRPO trainer, rollout collection, reward shaping, ablation drivers,
  and paired-eval analysis tools.
- `scripts/` — the SFT / dataset-building / behavior-evaluation pipeline (Baseline → SFT).
- `reports/` — experiment write-ups: baselines, SFT behavior analyses, PRM / rerank studies,
  the RL findings, and the mechanism analyses.

## Tech
Qwen2.5-7B · vLLM · PEFT / QLoRA · bitsandbytes · transformers · tau2-bench · on-policy GRPO.

*tau2-bench is an upstream dependency, cloned separately into `third_party/`. Trained
adapters, model weights, and run artifacts are kept out of the repo for size.*
