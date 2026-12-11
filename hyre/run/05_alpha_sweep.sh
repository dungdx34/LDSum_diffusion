#!/usr/bin/env bash
# 05 (optional) — alpha sensitivity on a deterministic validation subset.
source "$(dirname "$0")/common.sh"
DS=$ALPHA_DATASET; O=$OUT/outputs/alpha_val_$DS
read -r -a SETA <<< "$(set_args "$DS")"; use_loader "$DS"
launch "alpha_cache_$DS" "${PROJ[$DS]}" python "$S/alpha_sweep.py" --ckpt "${CKPT[$DS]}" --split "$SPLIT_VALID" \
  --stride "$ALPHA_STRIDE" --max_docs "$ALPHA_MAXDOCS" --batch_size "$BATCH" --out "$O" --stage cache "${SETA[@]}"
wait_all || exit 1
launch "alpha_decode_$DS" "${PROJ[$DS]}" python "$S/alpha_sweep.py" --ckpt "${CKPT[$DS]}" --split "$SPLIT_VALID" \
  --out "$O" --stage decode --alphas 0 0.05 0.1 0.3 0.5 1.0 "${SETA[@]}"
wait_all || exit 1
read -r -a BS <<< "$(bs_args)"
for F in "$O"/outputs_alpha*.jsonl; do
  A=$(basename "$F" .jsonl); A=${A#outputs_}
  launch "score_val_${A}_$DS" "$S" python "$S/rescore.py" --inputs "$F" --name "val_${A}_$DS" \
    --out "$OUT/scores/val_${A}_$DS" "${BS[@]}"
done
wait_all
