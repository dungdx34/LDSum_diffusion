#!/usr/bin/env bash
# =====================================================================================================
# 24_pipeline_sens.sh — sensitivity of HyRe to the hyperparameters that were fixed a priori (R4: "were alpha, L_p
# and c tuned?"; chunk ablation only 512 vs 1024). One variable changed at a time from the main model
# (k = 8, c = 512, L_p = 32), seed-1 protocol of the main model (frozen LED, repacked input, same losses,
# 1500 x 24 documents, checkpoint picked on validation, same decoding and scoring), then paired bootstrap vs the
# main model (v2frozen[clean]rp).
#   tracks <ds>_k4 <ds>_k16 (top-k)   <ds>_c256 <ds>_c1024 (chunk size)   <ds>_lp16 <ds>_lp64 (plan queries)
#   PIPE_TAG=sens GPU_LIST="0 1" TRACKS="booksum_k4 booksum_k16 booksum_c256 booksum_c1024 booksum_lp16 booksum_lp64" \
#     nohup bash run/24_pipeline_sens.sh > $OUT/pipeline_sens.out 2>&1 &
#   report: $OUT/PIPELINE_REPORT_SENS.md
# =====================================================================================================
source "$(dirname "$0")/common.sh"
REPORT=${REPORT_FILE:-$OUT/PIPELINE_REPORT_SENS.md}
source "$(dirname "$0")/pipe_lib.sh"
PIPE_TAG=${PIPE_TAG:-sens}
TRACKS=${TRACKS:-"booksum_k4 booksum_k16 booksum_c256 booksum_c1024 booksum_lp16 booksum_lp64"}

cl() { [[ $1 == arxiv || $1 == pubmed ]] && echo clean; }

track() {   # track DS SETTING   (k4 | k16 | c256 | c1024 | lp16 | lp64)
  local ds=$1 set=$2 c; c=$(cl "$ds")
  local extra=() opt v run main
  [[ -n $c ]] && extra=(--clean_targets 1)
  case $set in
    k*)  opt=(--top_k "${set#k}") ;;
    c*)  opt=(--chunk_size "${set#c}") ;;
    lp*) opt=(--n_queries "${set#lp}") ;;
    *) report "- unknown setting $set"; return ;;
  esac
  v=frozen${c}_${set}_rp; run=v2frozen${c}${set}rp; main=v2frozen${c}rp
  train "$ds" "$v" --dec_mode frozen --repack 1 "${opt[@]}" "${extra[@]}" || return
  local best; best=$(sweep_and_pick "$ds" "$v") || { report "- $ds $v: no checkpoint selected"; return; }
  report "\n## $ds: ${opt[*]}\nselected on validation: \`$best\`\n\n\`\`\`\n$(cat "$OUT/sweep/${ds}_pl_$v/SWEEP.md")\n\`\`\`"
  decode_test "$ds" "$run" infer_no_ddim.py --ckpt "$best" || return
  [[ -f $OUT/scores/${main}_$ds.per_doc.csv ]] && compare "$ds test: main model ($main: k=8, c=512, L_p=32) vs ${opt[*]} ($run)  [A = $main]" \
      "$OUT/scores/${main}_$ds.per_doc.csv" "$OUT/scores/${run}_$ds.per_doc.csv"
}

exec 9>"$OUT/state/pipeline_$PIPE_TAG.lock"; flock -n 9 || { echo "24_pipeline_sens.sh ($PIPE_TAG) is already running"; exit 1; }
report "\n# Pipeline sensitivity started $(date '+%F %T') on $(hostname), GPUs: ${GPUS[*]}, tracks: $TRACKS\n"
declare -A QUEUE=()
i=0
for t in $TRACKS; do g=${GPUS[$((i % ${#GPUS[@]}))]}; QUEUE[$g]="${QUEUE[$g]:-} $t"; i=$((i + 1)); done
pids=()
for g in "${!QUEUE[@]}"; do
  ( GPU=$g
    for t in ${QUEUE[$g]}; do log "GPU $g: $t"; track "${t%_*}" "${t##*_}"; log "$t finished"; done ) &
  pids+=($!)
  log "GPU $g runs:${QUEUE[$g]}"
done
for p in "${pids[@]}"; do wait "$p"; done
report "\n# Pipeline sensitivity finished $(date '+%F %T')\n"
log "all tracks finished; report: $REPORT"
