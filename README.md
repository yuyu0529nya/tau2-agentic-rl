# tau2-agentic-rl — RL post-training for multi-turn tool-calling agents (tau2-bench)

A **from-scratch GRPO** reinforcement-learning system for long-horizon, **multi-turn
tool-calling** customer-service agents on **tau2-bench (airline)** — a full
**Baseline → SFT → GRPO** pipeline, built end to end on vLLM + QLoRA. No veRL, no TRL —
the whole loop is my own.

## Headline result
**Held-out pass^1: base 0.20 → teacher-distilled SFT 0.41 → GRPO 0.55** (10-trial nail-down,
n=200 per checkpoint, every stage's paired bootstrap CI excluding 0; single-session peak 0.56).

The decisive evidence is a **controlled contrast**: the identical GRPO 2×2 ablation run from the
raw base is *all-null* — with base success ~20%, most rollout groups come back all-fail, so the
group-relative advantage has zero variance and there is no gradient (**gradient starvation**).
Warm-starting the same trainer from a teacher-trajectory distillation floor flips every arm to a
significant win. Three rigorous nulls → diagnosis → fix (distill, then RL) → confirmation.
Full write-up: [`reports/airline_distill_grpo.md`](reports/airline_distill_grpo.md).

> Companion repo: [**search-agent-rlvr**](https://github.com/yuyu0529nya/search-agent-rlvr) — the
> controlled-environment RL-science leg (verifiable-reward retrieval agent, EM 38.7% → 49.3%,
> n=2400 p<1e-30), where the over-optimization mechanisms and the anti-collapse levers used here
> were first studied in isolation.

## The system
- **Self-built GRPO trainer** adapted to tau2: normalizes tau2's flat tool-call dialect,
  groups rollouts by task, group-relative advantage with **outcome-variance gating**,
  **length-aware advantage**, and a rule-based **dense process reward** (outcome + β·process).
- **On-policy rollout harness** driving the tau2 agent / user-simulator machinery
  (N trials/task) into GRPO-format rollouts, with an independent self-hosted user-simulator.
- **Render-Twice-Diff multi-turn loss mask** — solves assistant-token alignment under the
  Qwen2.5 chat template, with a transformers-version self-check to prevent silent regressions.

## Rigorous evaluation & diagnosis (the heart of the project)
- **Paired `pass^k` evaluation framework** (N-trial, bootstrap CIs, McNemar) with a
  **seen/unseen split that detects train-set leakage**.
- **Systematic diagnosis of GRPO failure modes**, each verified with controlled ablations:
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
  the RL findings, and the failure-mode diagnoses.

## Tech
Qwen2.5-7B · vLLM · PEFT / QLoRA · bitsandbytes · transformers · tau2-bench · on-policy GRPO.

*tau2-bench is an upstream dependency, cloned separately into `third_party/`. Trained
adapters, model weights, and run artifacts are kept out of the repo for size.*
