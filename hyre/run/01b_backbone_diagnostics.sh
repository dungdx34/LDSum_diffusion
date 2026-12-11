#!/usr/bin/env bash
# 01b — does HyRe-DDPM improve on its own initialization? (Reviewer 4: "does not beat its own backbone")
# For each dataset, on the full test split with the SAME inputs, references and scoring:
#   led-init_<ds>        the initialization checkpoint (pretrained_primer, e.g. led-large-16384-pubmed), HyRe decoding
#   led-init-card_<ds>   the same checkpoint with the decoding of its model card
#   hyre-card_<ds>       HyRe-DDPM with the model-card decoding
#   hyre-noprefix_<ds>   HyRe-DDPM decoder without any prefix (encoder states only)
#   DATASETS="pubmed arxiv" bash run/01b_backbone_diagnostics.sh
source "$(dirname "$0")/common.sh"
for DS in ${DATASETS:-pubmed arxiv govreport booksum}; do
  have "${CKPT[$DS]:-}" || continue
  read -r -a SETA <<< "$(set_args "$DS")"; use_loader "$DS"
  C=(--ckpt "${CKPT[$DS]}" --split "$SPLIT_TEST" --batch_size "$BATCH" "${SETA[@]}")
  launch "infer_led-init_$DS"       "${PROJ[$DS]}" python "$S/infer_led.py" "${C[@]}" --decoding hyre     --out "$OUT/outputs/led-init_$DS"
  launch "infer_led-init-card_$DS"  "${PROJ[$DS]}" python "$S/infer_led.py" "${C[@]}" --decoding led_card --out "$OUT/outputs/led-init-card_$DS"
  launch "infer_hyre-card_$DS"      "${PROJ[$DS]}" python "$S/infer_no_ddim.py" "${C[@]}" --decoding led_card --out "$OUT/outputs/hyre-card_$DS"
  launch "infer_hyre-noprefix_$DS"  "${PROJ[$DS]}" python "$S/infer_no_ddim.py" "${C[@]}" --prefix_mode none --out "$OUT/outputs/hyre-noprefix_$DS"
done
wait_all
