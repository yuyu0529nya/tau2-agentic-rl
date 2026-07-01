# tau2-agentic-rl — RL post-training for multi-turn tool-calling agents (tau2-bench)

A **from-scratch GRPO** reinforcement-learning system for long-horizon, **multi-turn
tool-calling** customer-service agents on **tau2-bench (airline)** — a full
**Baseline → SFT → GRPO** pipeline, built end to end on vLLM + QLoRA. No veRL, no TRL —
the whole loop is my own.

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
