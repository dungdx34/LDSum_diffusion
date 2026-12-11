#!/usr/bin/env bash
# =====================================================================================================
# 22_pipeline_seeds.sh — training-seed variance (R4: "seeds and bootstrap"). Retrains the main model and the
# same-budget LED control with more seeds, EXACTLY the seed-1 protocol (same data, 1500 x 24 docs, frozen
# encoder, repacked input, checkpoint 500/1000/1500 picked on validation, same decoding), then
# seed_summary.py: mean +- std over seeds, per-seed differences, bootstrap of every seed pair.
#   <ds>_main   ours   (booksum/govreport: --dec_mode frozen --repack 1; arxiv/pubmed: + --clean_targets 1)
#   <ds>_ledft  LED-ft (--prefix none --dec_mode full --dec_lr $LEDFT_LR, + --clean_targets 1 on arxiv/pubmed)
#   <ds>_nodiff ours without the diffusion loss (--lambda_diff 0): is "removing diffusion" robust to seeds?
#     PIPE_TAG=seeds_nd GPU_LIST="0 1" TRACKS="booksum_nodiff" nohup bash run/22_pipeline_seeds.sh > $OUT/pipeline_seeds_nd.out 2>&1 &
# Seed 1 = the runs already reported (seed 10708). Seeds = $SEEDS (default "2 3"). BookSum ours seed 2 exists
# (frozen_seed2_rp / v2frozenseed2rp, from 12_pipeline_rp.sh) and is reused automatically.
# LED-ft: the learning rate selected on validation for seed 1 (1e-5 on booksum, arxiv, pubmed) for all seeds.
#
#   PIPE_TAG=seeds_b200 GPU_LIST="0 1" TRACKS="arxiv_main arxiv_ledft booksum_ledft booksum_main" \
#     nohup bash run/22_pipeline_seeds.sh > $OUT/pipeline_seeds_b200.out 2>&1 &
#   report: $OUT/PIPELINE_REPORT_SEEDS.md      summary only (any time):  SUMMARY_ONLY=1 bash run/22_pipeline_seeds.sh
# =====================================================================================================
source "$(dirname "$0")/common.sh"
REPORT=${REPORT_FILE:-$OUT/PIPELINE_REPORT_SEEDS.md}
source "$(dirname "$0")/pipe_lib.sh"
PIPE_TAG=${PIPE_TAG:-seeds}
TRACKS=${TRACKS:-"arxiv_main arxiv_ledft booksum_ledft booksum_main"}
SEEDS=${SEEDS:-"2 3"}
LEDFT_LR=${LEDFT_LR:-1e-5}

cl() { [[ $1 == arxiv || $1 == pubmed ]] && echo clean; }   # tag-free training summaries on arxiv/pubmed

track() {   # track DS KIND SEED
  local ds=$1 kind=$2 s=$3 c; c=$(cl "$ds")
  local extra=() v run
  [[ -n $c ]] && extra=(--clean_targets 1)
  if [[ $kind == main ]]; then
    v=frozen${c}_seed${s}_rp; run=v2frozen${c}seed${s}rp
    train "$ds" "$v" --dec_mode frozen --repack 1 --seed "$s" "${extra[@]}" || return
  elif [[ $kind == nodiff ]]; then
    v=frozennodiff${c}_seed${s}_rp; run=v2frozennodiff${c}seed${s}rp
    train "$ds" "$v" --dec_mode frozen --repack 1 --lambda_diff 0 --seed "$s" "${extra[@]}" || return
  else
    v=ledft${c}_lr${LEDFT_LR}_seed${s}_rp; run=ledft${c}seed${s}rp
    train "$ds" "$v" --prefix none --dec_mode full --dec_lr "$LEDFT_LR" --repack 1 --seed "$s" "${extra[@]}" || return
  fi
  local best; best=$(sweep_and_pick "$ds" "$v") || { report "- $ds $v: no checkpoint selected"; return; }
  report "\n## $ds $kind seed $s\nselected on validation: \`$best\`\n\n\`\`\`\n$(cat "$OUT/sweep/${ds}_pl_$v/SWEEP.md")\n\`\`\`"
  decode_test "$ds" "$run" infer_no_ddim.py --ckpt "$best"
}

summary_nodiff() {   # summary_nodiff DS : without vs with the diffusion loss, over seeds
  local ds=$1 c; c=$(cl "$ds")
  local nd ours=v2frozen${c}rp led=ledft${c}rp s
  [[ $ds == booksum ]] && nd=v2frozennodiffrp || nd=v2nodiff${c}rp
  for s in $SEEDS; do nd+=",v2frozennodiff${c}seed${s}rp"; ours+=",v2frozen${c}seed${s}rp"; led+=",ledft${c}seed${s}rp"; done
  report "\n### $ds: without (A) vs with the diffusion loss, over seeds\n\`\`\`\n$(python "$S/seed_summary.py" --scores "$OUT/scores" --ds "$ds" --a nodiff \
      --sys "nodiff=$nd" --sys "ours=$ours" --sys "LED-ft=$led" 2>&1)\n\`\`\`"
}

summary() {   # summary DS
  local ds=$1 c; c=$(cl "$ds")
  local ours=v2frozen${c}rp led=ledft${c}rp s
  for s in $SEEDS; do ours+=",v2frozen${c}seed${s}rp"; led+=",ledft${c}seed${s}rp"; done
  report "\n\`\`\`\n$(python "$S/seed_summary.py" --scores "$OUT/scores" --ds "$ds" --a ours \
      --sys "ours=$ours" --sys "LED-ft=$led" --sys "LED-init=base16krp" 2>&1)\n\`\`\`"
}

if [[ -n ${SUMMARY_ONLY:-} ]]; then
  : > "$REPORT.summary.tmp"; REPORT=$REPORT.summary.tmp
  for ds in ${DATASETS:-booksum arxiv govreport pubmed}; do
    if [[ ${TRACKS} == *"${ds}_nodiff"* ]]; then summary_nodiff "$ds"; else summary "$ds"; fi
  done
  cat "$REPORT"; rm -f "$REPORT" "$REPORT.lock"; exit 0
fi

exec 9>"$OUT/state/pipeline_$PIPE_TAG.lock"; flock -n 9 || { echo "22_pipeline_seeds.sh ($PIPE_TAG) is already running"; exit 1; }
report "\n# Pipeline seeds started $(date '+%F %T') on $(hostname), GPUs: ${GPUS[*]}, tracks: $TRACKS, seeds: $SEEDS\n"
# one job = (track, seed); jobs are dealt to the GPUs round-robin, seed-major so that every track gets seed 2 first
JOBS=()
for s in $SEEDS; do for t in $TRACKS; do JOBS+=("$t:$s"); done; done
declare -A QUEUE=()
i=0
for j in "${JOBS[@]}"; do g=${GPUS[$((i % ${#GPUS[@]}))]}; QUEUE[$g]="${QUEUE[$g]:-} $j"; i=$((i + 1)); done
pids=()
for g in "${!QUEUE[@]}"; do
  ( GPU=$g
    for j in ${QUEUE[$g]}; do
      t=${j%:*} s=${j##*:}; log "GPU $g: $t seed $s"
      track "${t%_*}" "${t##*_}" "$s"; log "$t seed $s finished"
    done ) &
  pids+=($!)
  log "GPU $g runs:${QUEUE[$g]}"
done
for p in "${pids[@]}"; do wait "$p"; done
for ds in $(for t in $TRACKS; do echo "${t%_*}"; done | sort -u); do
  if [[ $TRACKS == *"${ds}_nodiff"* ]]; then summary_nodiff "$ds"; else summary "$ds"; fi
done
report "\n# Pipeline seeds finished $(date '+%F %T')\n"
log "all tracks finished; report: $REPORT"
