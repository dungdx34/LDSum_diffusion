#!/usr/bin/env bash
# 06 (optional, longest) — NARP training variants, run inside the project of TRAIN_DATASET.
# Apply the narp_training_variants.py patch to that project's gaussian_diffusion_mem.py first.
source "$(dirname "$0")/common.sh"
P=${PROJ[$TRAIN_DATASET]}
grep -q "build_training_prefix" "$P/src/modeling/diffusion/gaussian_diffusion_mem.py" 2>/dev/null || \
  { echo "STOP: patch not applied in $P/src/modeling/diffusion/gaussian_diffusion_mem.py (see narp_training_variants.py)"; exit 1; }
for V in "${TRAIN_VARIANTS[@]}"; do
  NAME=${V%%:*}; ENVS=${V#*:}
  VOUT="$OUT/train_${TRAIN_DATASET}_$NAME"; mkdir -p "$VOUT"
  CMD=${TRAIN_CMD//\{OUT\}/$VOUT}
  launch "train_${TRAIN_DATASET}_$NAME" "$P" env $ENVS PYTHONPATH="$S:$P" bash -c "$CMD"
done
wait_all
