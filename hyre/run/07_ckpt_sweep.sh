#!/usr/bin/env bash
# 07 — checkpoint sweep on a VALIDATION subset: is the drop below the initialization caused by training
# too long (overfitting / drift of the decoder), and does the prefix help at any checkpoint?
# For every EMA checkpoint in the results folder of the dataset (or the ones in CKPTS), with the SAME
# decoding (HyRe default) and the same ~200 validation documents:
#   <step>_prefix     HyRe-DDPM, prefix = z_plan (alpha = 0)
#   <step>_noprefix   the same decoder without prefix
#   led-init          the initialization checkpoint (pretrained_primer)
# Then scores everything against the raw validation references and prints one table.
#
#   DS=govreport bash run/07_ckpt_sweep.sh
#   DS=govreport STRIDE=5 CKPTS="ema_0.9999_005000.pt ema_0.9999_010000.pt" bash run/07_ckpt_sweep.sh
#   DS=govreport NOPREFIX=0 bash run/07_ckpt_sweep.sh        # prefix runs only (half the cost)
# Other checkpoint folders / options (v2 training, global attention test):
#   DS=govreport RESDIR=$OUT/train_v2/govreport_frozen PATTERN='ema_*.pt' TAG=v2_frozen bash run/07_ckpt_sweep.sh
#   DS=govreport CKPTS="ema_0.9999_020000.pt" SWEEP_ARGS="--global_attn 1" TAG=gattn NOPREFIX=0 bash run/07_ckpt_sweep.sh
#   DS=govreport PATTERN='model*.pt' TAG=raw bash run/07_ckpt_sweep.sh                 # raw (non-EMA) weights
# About 200 docs x 3 s = 10 min per run on one B200; several runs share a GPU (SLOTS_PER_GPU in common.sh).
source "$(dirname "$0")/common.sh"
LOCK=$OUT/state/sweep_${DS:-x}${TAG:+_$TAG}.lock; mkdir -p "$OUT/state"
exec 9>"$LOCK"; flock -n 9 || { echo "another 07_ckpt_sweep.sh for DS=$DS is already running; stop it first"; exit 1; }
DS=${DS:?set DS=govreport|pubmed|arxiv|booksum}
STRIDE=${STRIDE:-5}
MAXD=${MAX_DOCS:-200}
RES=${RESDIR:-$(dirname "${CKPT[$DS]}")}
PATTERN=${PATTERN:-ema_*.pt}
TAG=${TAG:-}
W=$OUT/sweep/$DS${TAG:+_$TAG}; mkdir -p "$W"
read -r -a XA <<< "${SWEEP_ARGS:-}"
if [[ -n ${CKPTS:-} ]]; then LIST=(); for c in $CKPTS; do LIST+=("$RES/$c"); done
else mapfile -t LIST < <(ls "$RES"/$PATTERN | sort); fi
echo "checkpoints (${#LIST[@]}):"; printf '  %s\n' "${LIST[@]}"
read -r -a SETA <<< "$(set_args "$DS")"; use_loader "$DS"
SUB=(--split "$SPLIT_VALID" --stride "$STRIDE" --max_docs "$MAXD" --batch_size "$BATCH" "${SETA[@]}")

# 1) inference
J=sweep_${DS}${TAG:+_$TAG}
launch "${J}_led-init" "${PROJ[$DS]}" python "$S/infer_led.py" --ckpt "${CKPT[$DS]}" "${SUB[@]}" \
  --decoding hyre --out "$W/led-init"
for C in "${LIST[@]}"; do
  B=$(basename "$C" .pt)
  if [[ $B == model_* ]]; then STEP=${B#model_}; K="model-"        # raw weights (v2: model_000500.pt)
  elif [[ $B == model* ]]; then STEP=${B#model}; K="model-"        # raw weights (submitted run: model020000.pt)
  else STEP=${B##*_}; K=""; fi                                     # EMA weights
  launch "${J}_${K}${STEP}_prefix" "${PROJ[$DS]}" python "$S/infer_no_ddim.py" --ckpt "$C" "${SUB[@]}" "${XA[@]}" \
    --out "$W/${K}${STEP}_prefix"
  [[ ${NOPREFIX:-1} == 1 ]] && launch "${J}_${K}${STEP}_noprefix" "${PROJ[$DS]}" python "$S/infer_no_ddim.py" \
    --ckpt "$C" "${SUB[@]}" "${XA[@]}" --prefix_mode none --out "$W/${K}${STEP}_noprefix"
done
wait_all || echo "some inference jobs failed; scoring the finished ones"

# 2) scoring against the raw validation references
read -r -a BS <<< "$(bs_args)"
RR=()
if have "${RAW_VALID[$DS]:-}"; then
  REFS=$OUT/refs/${DS}_valid.jsonl; mkdir -p "$OUT/refs"
  [[ -f $REFS ]] || python "$S/export_refs.py" --input "${RAW_VALID[$DS]}" --out "$REFS"
  RR=(--raw_refs "$REFS")
else echo "WARNING: no RAW_VALID[$DS]; scoring against the (truncated) decoded references"; fi
for F in "$W"/*/outputs.jsonl; do
  D=$(dirname "$F"); N=$(basename "$D")
  [[ -f $D/config.json ]] || { echo "skip scoring $N: inference not finished (no config.json)"; continue; }
  [[ -f $W/$N.score.json && -z ${FORCE:-} ]] && continue
  launch "${J/sweep_/sweepscore_}_$N" "$S" python "$S/rescore.py" --inputs "$F" --name "$N" --out "$W/$N.score" "${RR[@]}" "${BS[@]}"
done
wait_all
python "$S/sweep_table.py" "$W" | tee "$W/SWEEP.md"
