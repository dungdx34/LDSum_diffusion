#!/usr/bin/env bash
# 01 — GPU jobs, queued over $GPUS; each runs inside the project of its dataset:
#   * HyRe inference without DDIM on the full test split of each dataset
#   * arXiv ablation checkpoints re-decoded with alpha = 0
#   * leakage diagnostic on arXiv validation
#   DATASETS="pubmed arxiv" bash run/01_infer.sh   # restrict to some datasets
source "$(dirname "$0")/common.sh"
for DS in ${DATASETS:-pubmed arxiv govreport booksum}; do
  have "${CKPT[$DS]:-}" || { echo "skip $DS: checkpoint ${CKPT[$DS]:-?} not found"; continue; }
  [[ -f $OUT/state/smoke_$DS.done ]] || echo "[warn] no smoke test for $DS yet (DS=$DS bash run/00_smoke_test.sh)"
  read -r -a SETA <<< "$(set_args "$DS")"; use_loader "$DS"
  launch "infer_$DS" "${PROJ[$DS]}" python "$S/infer_no_ddim.py" --ckpt "${CKPT[$DS]}" --split "$SPLIT_TEST" \
    --batch_size "$BATCH" --check_allclose 1 --out "$OUT/outputs/hyre_$DS" "${SETA[@]}"
done
read -r -a SETX <<< "$(set_args arxiv)"; use_loader arxiv
for K in "${!ABL[@]}"; do
  have "${ABL[$K]}" || continue
  launch "infer_abl_$K" "$ABL_PROJ" python "$S/infer_no_ddim.py" --ckpt "${ABL[$K]}" --split "$SPLIT_TEST" \
    --batch_size "$BATCH" --out "$OUT/outputs/abl_${K}_arxiv" "${SETX[@]}"
done
have "${CKPT[arxiv]:-}" && launch "leak_arxiv" "${PROJ[arxiv]}" python "$S/leak_check.py" --ckpt "${CKPT[arxiv]}" \
  --split "$SPLIT_VALID" --max_docs 400 --batch_size 8 --out "$OUT/analysis/leak_arxiv.json" "${SETX[@]}"
wait_all
