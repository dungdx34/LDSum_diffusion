#!/usr/bin/env bash
# 08 — fine-tune HyRe-DDPM v2 (v2/hyre_v2.py lists the 10 fixes) from the LED initialisation.
# One training job per GPU; resumable (re-run the same command after an interruption).
#
#   DS=govreport bash run/08_train_v2.sh                          # default variant: frozen
#   DS=govreport VARIANTS="frozen xattn xattn_noprefix" GPU_LIST="0 1 2" bash run/08_train_v2.sh
#   DS=govreport TRAIN_ARGS="--total_steps 1500 --micro 4 --accum 6" bash run/08_train_v2.sh
#
# variants
#   frozen          decoder frozen; only the plan/prefix (+ diffusion heads) are trained.  Control = LED-init itself.
#   frozen_nodiff   same without the denoising loss (ablation: does the diffusion objective help?)
#   frozen_noreason same without the plan regression loss (ablation)
#   xattn           decoder cross-attention also trained (by the AR loss only, lr 1e-5)
#   xattn_noprefix  matched control for xattn: same training, no prefix
#   frozen_w4k / frozen_w8k   decoder attends to the first 4K / 8K source tokens only; the memory covers the whole
#                   16K source. Matched baseline = the same checkpoint with --prefix_mode none (LED-init, 4K/8K window)
# Then evaluate the checkpoints on validation (prints the table):
#   DS=govreport RESDIR=$OUT/train_v2/govreport_frozen TAG=v2_frozen bash run/07_ckpt_sweep.sh
source "$(dirname "$0")/common.sh"
DS=${DS:?set DS=govreport|pubmed|arxiv|booksum}
P=${PROJ[$DS]}
BASE_ARGS=$(dirname "${CKPT[$DS]}")/training_args.json
have "$BASE_ARGS" || { echo "missing $BASE_ARGS"; exit 1; }
# the dataloader and the split names the submitted run was trained with (from its main_fast.py)
MF=$P/main_fast.py
LOADER=${V2_LOADER:-$(grep -oP "^from \K\w+(?= import get_dataloader_summ)" "$MF" 2>/dev/null | head -1)}
LOADER=${LOADER:-dataloading_mem_infer}
VSPLIT=${V2_VALID_SPLIT:-$(grep -oP "get_dataloader_summ\(args, tokenizer, '\K\w+" "$MF" 2>/dev/null | sed -n 2p)}
VSPLIT=${VSPLIT:-validation}
echo "project $P | loader $LOADER | valid split $VSPLIT | base args $BASE_ARGS"
read -r -a TA <<< "${TRAIN_ARGS:-}"
declare -A VOPT=(
  [frozen]="--dec_mode frozen"
  [frozen_nodiff]="--dec_mode frozen --lambda_diff 0"
  [frozen_noreason]="--dec_mode frozen --lambda_reason 0"
  [frozen_w4k]="--dec_mode frozen --direct_len 4096"
  [frozen_w8k]="--dec_mode frozen --direct_len 8192"
  [xattn]="--dec_mode xattn"
  [xattn_noprefix]="--dec_mode xattn --prefix none"
)
for V in ${VARIANTS:-frozen}; do
  [[ -n ${VOPT[$V]:-} ]] || { echo "unknown variant $V"; continue; }
  read -r -a VO <<< "${VOPT[$V]}"
  O=$OUT/train_v2/${DS}_$V; mkdir -p "$O"
  launch "train_v2_${DS}_$V" "$P" env PYTHONPATH="$P" python "$S/v2/main_v2.py" --base_args "$BASE_ARGS" --out "$O" \
    --dataloader "$LOADER" --valid_split "$VSPLIT" "${VO[@]}" "${TA[@]}"
done
wait_all
echo "evaluate:  DS=$DS RESDIR=$OUT/train_v2/${DS}_<variant> TAG=v2_<variant> bash run/07_ckpt_sweep.sh"
