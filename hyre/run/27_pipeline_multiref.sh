#!/usr/bin/env bash
# =====================================================================================================
# 27_pipeline_multiref.sh — stochastic plan on BookSum, which has ~2 reference summaries per chapter
# (multiref_stats.py): does a diffusion prior capture the variation between the references?
#   booksum_latent2   stochastic plan with a latent that is used from the start: from_lat initialised small
#                     (latent_init small) and the latent modules trained with a 10x learning rate; decoded with
#                     4 prior-sampling seeds, latent 0, and the posterior latent of each example's own reference
#                     (oracle); then multiref_eval.py
#   booksum_latentold the stochastic plan of 26_pipeline_diffusion.sh (v2latentrp): posterior (oracle) decoding and
#                     multiref_eval.py on its existing outputs
#   PIPE_TAG=mref GPU_LIST="0 1" TRACKS="booksum_latent2 booksum_latentold" \
#     nohup bash run/27_pipeline_multiref.sh > $OUT/pipeline_multiref.out 2>&1 &
#   report: $OUT/PIPELINE_REPORT_MULTIREF.md
# =====================================================================================================
source "$(dirname "$0")/common.sh"
REPORT=$OUT/PIPELINE_REPORT_MULTIREF.md
source "$(dirname "$0")/pipe_lib.sh"
PIPE_TAG=${PIPE_TAG:-mref}
TRACKS=${TRACKS:-"booksum_latent2 booksum_latentold"}
sc=$OUT/scores
MR=$OUT/analysis/multiref

decode_test_env() {   # decode_test_env DS RUNNAME "ENV=VAL ..." ARGS...
  local ds=$1 r=$2 envs=$3; shift 3
  local n=${r}_$ds
  # shellcheck disable=SC2086
  step "test_$n" "${PROJ[$ds]}" env $envs python "$S/infer_no_ddim.py" --split test --batch_size "$IBATCH" --out "$OUT/outputs/$n" "$@" || return 1
  [[ -f $OUT/scores/$n.json ]] && return 0
  step "score_$n" "$S" python "$S/rescore.py" --inputs "$OUT/outputs/$n/outputs.jsonl" --name "$n" \
      --out "$OUT/scores/$n" --raw_refs "$(refs "$ds" test)" "${BSA[@]}"
}

groups() {   # groups.json of the BookSum test split (multiref_stats.py), once
  [[ -f $MR/groups_booksum_test.json ]] && return 0
  step "multiref_stats_booksum" "$S" python "$S/multiref_stats.py" --files "booksum:test=${RAW_TEST[booksum]}" --out "$MR"
}

mref_eval() {   # mref_eval LABEL DET POST SAMPLE_RUNS...
  local lab=$1 det=$2 post=$3; shift 3
  local smp=() r
  for r in "$@"; do [[ -f $OUT/outputs/${r}_booksum/outputs.jsonl ]] && smp+=("$OUT/outputs/${r}_booksum/outputs.jsonl"); done
  groups || return
  local o=$MR/eval_$lab
  step "mref_eval_$lab" "$S" python "$S/multiref_eval.py" --groups "$MR/groups_booksum_test.json" --raw "${RAW_TEST[booksum]}" \
      --det "$OUT/outputs/${det}_booksum/outputs.jsonl" --samples "${smp[@]}" \
      ${post:+--post "$OUT/outputs/${post}_booksum/outputs.jsonl"} --out "$o" --label "$lab" \
    && report "\n$(cat "$o/MULTIREF_EVAL.md")"
}

track_latent2() {
  local ds=booksum v=latent2_rp best
  train "$ds" "$v" --prefix latent --dec_mode frozen --repack 1 --lambda_reason 0 --lambda_diff 0 \
      --latent_init small --latent_lr_mult 10 || return
  best=$(sweep_and_pick "$ds" "$v") || { report "- $ds $v: no checkpoint selected"; return; }
  report "\n## $ds, stochastic plan v2 (latent_init small, latent lr x10), prior sample seed 0\nselected on validation: \`$best\`\n\n\`\`\`\n$(cat "$OUT/sweep/${ds}_pl_$v/SWEEP.md")\n\`\`\`"
  report "\nlast validation (teacher-forced; posterior = oracle latent from the reference):\n\`\`\`\n$(grep '"event": "eval"' "$OUT/train_v2/${ds}_$v/log.jsonl" | tail -1)\n\`\`\`"
  decode_test "$ds" v2latent2rp infer_no_ddim.py --ckpt "$best"
  decode_test_env "$ds" v2latent2s1rp "HYRE_LATENT_SEED=1" --ckpt "$best"
  decode_test_env "$ds" v2latent2s2rp "HYRE_LATENT_SEED=2" --ckpt "$best"
  decode_test_env "$ds" v2latent2s3rp "HYRE_LATENT_SEED=3" --ckpt "$best"
  decode_test_env "$ds" v2latent2zerorp "HYRE_LATENT_INFER=zero" --ckpt "$best"
  decode_test_env "$ds" v2latent2postrp "HYRE_LATENT_INFER=posterior" --ckpt "$best"
  compare "$ds test: stochastic plan v2, prior sample vs latent 0  [A = sample]" "$sc/v2latent2rp_$ds.per_doc.csv" "$sc/v2latent2zerorp_$ds.per_doc.csv"
  compare "$ds test: stochastic plan v2, posterior (oracle) vs latent 0  [A = posterior]" "$sc/v2latent2postrp_$ds.per_doc.csv" "$sc/v2latent2zerorp_$ds.per_doc.csv"
  compare "$ds test: stochastic plan v2, prior sample vs deterministic plan (AR only)  [A = sample]" "$sc/v2latent2rp_$ds.per_doc.csv" "$sc/v2aronlyrp_$ds.per_doc.csv"
  compare "$ds test: stochastic plan v2, prior sample vs LED-ft  [A = sample]" "$sc/v2latent2rp_$ds.per_doc.csv" "$sc/ledftrp_$ds.per_doc.csv"
  identity "$ds" v2latent2rp v2latent2s1rp
  identity "$ds" v2latent2rp v2latent2zerorp
  mref_eval latent2 v2latent2zerorp v2latent2postrp v2latent2rp v2latent2s1rp v2latent2s2rp v2latent2s3rp
}

track_latentold() {
  local ds=booksum best
  best=$(python "$S/v2/select_best.py" "$OUT/sweep/${ds}_pl_latent_rp") || { report "- latentold: sweep not found"; return; }
  decode_test_env "$ds" v2latentpostrp "HYRE_LATENT_INFER=posterior" --ckpt "$OUT/train_v2/${ds}_latent_rp/$best"
  compare "$ds test: stochastic plan v1, posterior (oracle) vs latent 0  [A = posterior]" "$sc/v2latentpostrp_$ds.per_doc.csv" "$sc/v2latentzerorp_$ds.per_doc.csv"
  mref_eval latent1 v2latentzerorp v2latentpostrp v2latentrp v2latentseed1rp
}

run_track() {
  case $1 in
    booksum_latent2) track_latent2 ;;
    booksum_latentold) track_latentold ;;
    *) log "unknown track $1" ;;
  esac
  log "track $1 finished"
}

exec 9>"$OUT/state/pipeline_$PIPE_TAG.lock"; flock -n 9 || { echo "27_pipeline_multiref.sh ($PIPE_TAG) is already running"; exit 1; }
report "\n# Pipeline multiref started $(date '+%F %T') on $(hostname), GPUs: ${GPUS[*]}, tracks: $TRACKS\n"
declare -A QUEUE=()
i=0
for t in $TRACKS; do g=${GPUS[$((i % ${#GPUS[@]}))]}; QUEUE[$g]="${QUEUE[$g]:-} $t"; i=$((i + 1)); done
pids=()
for g in "${!QUEUE[@]}"; do
  ( GPU=$g; for t in ${QUEUE[$g]}; do log "GPU $g: track $t"; run_track "$t"; done ) &
  pids+=($!)
  log "GPU $g runs:${QUEUE[$g]}"
done
for p in "${pids[@]}"; do wait "$p"; done
report "\n# Pipeline multiref finished $(date '+%F %T')\n"
log "all tracks finished; report: $REPORT"
