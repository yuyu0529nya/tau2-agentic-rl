#!/usr/bin/env bash
# Box-side auto-chain: wait for line-1 GRPO (grpo_from_sft_0703c) to finish, then fire the
# saturday pipeline (mega-212 SFT -> GRPO-from-mega). Survives SSH disconnect (setsid).
# GPUs are ours exclusively, so the ONLY reason to wait is VRAM (both cards busy during line 1).
cd /data/yujuntao/yuyu
LOG=logs/chain_sat.log
{
  echo "[chain] armed $(date); waiting for grpo_from_sft_0703c to finish (ABLATION_ANALYSIS_DONE)"
  # wait until line-1 master.log reports done OR its process is gone
  for i in $(seq 1 240); do   # up to 240 * 60s = 4h ceiling
    if grep -q "ABLATION_ANALYSIS_DONE" outputs/grpo_from_sft_0703c/master.log 2>/dev/null; then
      echo "[chain] line-1 DONE at $(date)"; break
    fi
    if ! pgrep -u yujuntao -f 'grpo_from_sft_0703c\|grpo_ablation_4way' >/dev/null 2>&1; then
      # process gone; give the log a moment then check
      sleep 10
      grep -q "ABLATION_ANALYSIS_DONE" outputs/grpo_from_sft_0703c/master.log 2>/dev/null \
        && { echo "[chain] line-1 done (proc gone) $(date)"; break; } \
        || { echo "[chain] WARN line-1 proc gone WITHOUT done marker $(date) — firing anyway after GPU check"; break; }
    fi
    sleep 60
  done
  # ensure our GPUs are actually free before launching (line-1 trap should have freed them)
  for i in $(seq 1 30); do
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | while read p; do ps -o user= -p "$p" 2>/dev/null; done | grep -c yujuntao)
    [ "${busy:-0}" -eq 0 ] && { echo "[chain] GPUs free of our procs $(date)"; break; }
    echo "[chain] waiting for our GPU procs to exit ($busy left) $(date)"; sleep 20
  done
  echo "[chain] launching saturday pipeline $(date)"
  setsid nohup bash scripts/grpo/master_saturday_0704.sh >> logs/saturday_0704.log 2>&1 < /dev/null &
  echo "[chain] saturday launched pid=$! $(date)"
} >> "$LOG" 2>&1
