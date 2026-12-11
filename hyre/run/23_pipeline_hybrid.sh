#!/usr/bin/env bash
# =====================================================================================================
# 23_pipeline_hybrid.sh — ablation of the HYBRID read of the plan (what gives HyRe its name): the 32 plan queries
# attend to (a) the chunk memory AND the token states of the top-k chunks (main model, v2frozenrp), or only to
#   <ds>_mem   (b) the chunk memory            (--read memory; the top-k retrieval is not used)
#   <ds>_tok   (c) the tokens of the top-k chunks (--read tokens)
# Everything else is the seed-1 protocol of the main model (frozen LED, repacked input, same losses, 1500 x 24
# documents, checkpoint 500/1000/1500 picked on validation, same decoding and scoring), then paired bootstrap of
# the main model vs each variant, vs LED-init and vs the input-independent prefix (if scored).
#   PIPE_TAG=hybrid GPU_LIST="0 1" TRACKS="booksum_mem booksum_tok" \
#     nohup bash run/23_pipeline_hybrid.sh > $OUT/pipeline_hybrid.out 2>&1 &
#   report: $OUT/PIPELINE_REPORT_HYBRID.md
# =====================================================================================================
source "$(dirname "$0")/common.sh"
REPORT=${REPORT_FILE:-$OUT/PIPELINE_REPORT_HYBRID.md}
source "$(dirname "$0")/pipe_lib.sh"
PIPE_TAG=${PIPE_TAG:-hybrid}
TRACKS=${TRACKS:-"booksum_mem booksum_tok"}

cl() { [[ $1 == arxiv || $1 == pubmed ]] && echo clean; }

track() {   # track DS KIND   (KIND = mem | tok)
  local ds=$1 kind=$2 c; c=$(cl "$ds")
  local mode extra=() v run main
  [[ $kind == mem ]] && mode=memory || mode=tokens
  [[ -n $c ]] && extra=(--clean_targets 1)
  v=frozen${c}_read${kind}_rp; run=v2frozen${c}read${kind}rp; main=v2frozen${c}rp
  train "$ds" "$v" --dec_mode frozen --repack 1 --read "$mode" "${extra[@]}" || return
  local best; best=$(sweep_and_pick "$ds" "$v") || { report "- $ds $v: no checkpoint selected"; return; }
  report "\n## $ds: plan reads $mode only\nselected on validation: \`$best\`\n\n\`\`\`\n$(cat "$OUT/sweep/${ds}_pl_$v/SWEEP.md")\n\`\`\`"
  decode_test "$ds" "$run" infer_no_ddim.py --ckpt "$best" || return
  local r
  for r in "$main" base16krp v2staticrp; do
    [[ -f $OUT/scores/${r}_$ds.per_doc.csv ]] || continue
    compare "$ds test: hybrid read ($main) vs $mode only ($run)  [A = $main]" \
        "$OUT/scores/${main}_$ds.per_doc.csv" "$OUT/scores/${run}_$ds.per_doc.csv"
    [[ $r == "$main" ]] && continue
    compare "$ds test: $mode only ($run) vs $r  [A = $run]" "$OUT/scores/${run}_$ds.per_doc.csv" "$OUT/scores/${r}_$ds.per_doc.csv"
  done
}

exec 9>"$OUT/state/pipeline_$PIPE_TAG.lock"; flock -n 9 || { echo "23_pipeline_hybrid.sh ($PIPE_TAG) is already running"; exit 1; }
report "\n# Pipeline hybrid-read ablation started $(date '+%F %T') on $(hostname), GPUs: ${GPUS[*]}, tracks: $TRACKS\n"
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
report "\n# Pipeline hybrid-read ablation finished $(date '+%F %T')\n"
log "all tracks finished; report: $REPORT"
