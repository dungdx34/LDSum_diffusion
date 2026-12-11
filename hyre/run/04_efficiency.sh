#!/usr/bin/env bash
# 04 — inference cost. Run ALONE on an idle GPU, otherwise latencies are wrong.
#   EFF_GPU_OVERRIDE=1 bash run/04_efficiency.sh
source "$(dirname "$0")/common.sh"
if [[ $(job_state efficiency) == done && -z "${FORCE:-}" ]]; then echo "efficiency already done (FORCE=1 to rerun)"; exit 0; fi
G=${EFF_GPU_OVERRIDE:-$EFF_GPU}
if command -v nvidia-smi >/dev/null; then
  BUSY=$(nvidia-smi -i "$G" --query-compute-apps=pid --format=csv,noheader | wc -l)
  [[ $BUSY -gt 0 && -z "${FORCE:-}" ]] && { echo "GPU $G is busy ($BUSY processes): latencies would be wrong. Free it or FORCE=1."; exit 1; }
fi
DS=$EFF_DATASET
read -r -a SETA <<< "$(set_args "$DS")"; use_loader "$DS"
LEDA=(); [[ -n $LED_MODEL_EFF ]] && LEDA=(--led_path "$LED_MODEL_EFF")
CUDA_VISIBLE_DEVICES=$G MASTER_PORT=29490 OPENAI_LOGDIR="$OUT/logs/efficiency" \
  bash "$HERE/_job.sh" efficiency "${PROJ[$DS]}" python "$S/profile_efficiency.py" --ckpt "${CKPT[$DS]}" \
  --split "$SPLIT_TEST" "${LEDA[@]}" --lengths 2048 4096 8192 16384 --n_per_len 20 --n_ddim 5 \
  --throughput_bs 8 --out "$OUT/analysis/efficiency_$DS" "${SETA[@]}" 2>&1 | tee "$OUT/logs/efficiency.log"
