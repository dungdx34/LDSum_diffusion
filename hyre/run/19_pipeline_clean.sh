#!/usr/bin/env bash
# =====================================================================================================
# 19_pipeline_clean.sh — PubMed/arXiv retrained on CLEAN training summaries (--clean_targets 1: <S>, </S>,
# <sent-sep> removed; the earlier v2 runs learned to generate those tags, ~5-8 per summary, LED none).
#   <ds>_gatedclean   gated prefix (17_pipeline_gated.sh setting) + clean targets   <- the final method
#   <ds>_frozenclean  ungated (concatenated) prefix, main setting + clean targets   <- ablation: is the gate needed?
#   <ds>_staticclean  input-independent prefix (same modules, same size) + clean targets  <- control, Table 4
#     PIPE_TAG=static GPU_LIST="0 1" TRACKS="arxiv_staticclean pubmed_staticclean" nohup bash run/19_pipeline_clean.sh > $OUT/pipeline_static.out 2>&1 &
#   <ds>_nodiffclean  main model without the diffusion loss (lambda_diff 0) + clean targets  <- Table 6 on arXiv/PubMed
#   <ds>_nodiff       same, original targets (Gov-Report; BookSum already done)               <- Table 6 on Gov-Report
#     PIPE_TAG=nodiff GPU_LIST="0 1" TRACKS="arxiv_nodiffclean pubmed_nodiffclean govreport_nodiff" nohup bash run/19_pipeline_clean.sh > $OUT/pipeline_nodiff.out 2>&1 &
# train -> validation sweep -> test -> bootstrap vs LED-init (+ tag count of the outputs, must be ~0)
#   PIPE_TAG=c_b200 GPU_LIST="0 1" TRACKS="pubmed_gatedclean arxiv_gatedclean pubmed_frozenclean arxiv_frozenclean" \
#     nohup bash run/19_pipeline_clean.sh > $OUT/pipeline_clean.out 2>&1 &
#   report: $OUT/PIPELINE_REPORT_CLEAN.md
# =====================================================================================================
source "$(dirname "$0")/common.sh"
REPORT=$OUT/PIPELINE_REPORT_CLEAN.md
source "$(dirname "$0")/pipe_lib.sh"
PIPE_TAG=${PIPE_TAG:-clean}
TRACKS=${TRACKS:-"pubmed_gatedclean arxiv_gatedclean pubmed_frozenclean arxiv_frozenclean"}
declare -A VARGS=(
  [gatedclean]="--prefix gated --dec_mode frozen --repack 1 --lambda_diff 0 --clean_targets 1"
  [frozenclean]="--dec_mode frozen --repack 1 --clean_targets 1"
  [staticclean]="--prefix static --dec_mode frozen --repack 1 --clean_targets 1"
  [nodiffclean]="--dec_mode frozen --repack 1 --clean_targets 1 --lambda_diff 0"
  [nodiff]="--dec_mode frozen --repack 1 --lambda_diff 0"
)
declare -A RUNNAME=([gatedclean]=v2gatedcleanrp [frozenclean]=v2frozencleanrp [staticclean]=v2staticcleanrp
                    [nodiffclean]=v2nodiffcleanrp [nodiff]=v2nodiffrp)

tags_per_summary() {
  python - "$1" <<'PY'
import json, re, sys
tag = re.compile(r"<\s*/?\s*S\s*>|sent-sep")
g = [json.loads(l)["gen"] for l in open(sys.argv[1]) if l.strip()]
print(f"{sum(len(tag.findall(x)) for x in g) / max(len(g), 1):.2f}")
PY
}

track() {
  local ds=$1 kind=$2 v=${2}_rp run=${RUNNAME[$2]}
  # shellcheck disable=SC2086
  train "$ds" "$v" ${VARGS[$kind]} || return
  local best; best=$(sweep_and_pick "$ds" "$v") || { report "- $ds $v: no checkpoint selected"; return; }
  report "\n## $ds, $kind (clean training summaries)\nselected on validation: \`$best\`\n\n\`\`\`\n$(cat "$OUT/sweep/${ds}_pl_$v/SWEEP.md")\n\`\`\`"
  decode_test "$ds" "$run" infer_no_ddim.py --ckpt "$best"
  local sc=$OUT/scores
  report "\ntags per generated summary (test): $(tags_per_summary "$OUT/outputs/${run}_$ds/outputs.jsonl" 2>/dev/null)"
  compare "$ds test: $kind vs LED-init  [A = $kind]" "$sc/${run}_$ds.per_doc.csv" "$sc/base16krp_$ds.per_doc.csv"
  [[ $kind == gatedclean && -f $sc/v2frozencleanrp_$ds.per_doc.csv ]] && compare "$ds test: gated vs ungated, both clean  [A = gated]" \
      "$sc/v2gatedcleanrp_$ds.per_doc.csv" "$sc/v2frozencleanrp_$ds.per_doc.csv"
  [[ $kind == frozenclean && -f $sc/v2gatedcleanrp_$ds.per_doc.csv ]] && compare "$ds test: gated vs ungated, both clean  [A = gated]" \
      "$sc/v2gatedcleanrp_$ds.per_doc.csv" "$sc/v2frozencleanrp_$ds.per_doc.csv"
  [[ $kind == staticclean && -f $sc/v2frozencleanrp_$ds.per_doc.csv ]] && compare "$ds test: memory plan vs input-independent prefix  [A = HyRe, B = static]" \
      "$sc/v2frozencleanrp_$ds.per_doc.csv" "$sc/v2staticcleanrp_$ds.per_doc.csv"
  [[ $kind == staticclean && -f $sc/ledftcleanrp_$ds.per_doc.csv ]] && compare "$ds test: input-independent prefix vs LED-ft  [A = static]" \
      "$sc/v2staticcleanrp_$ds.per_doc.csv" "$sc/ledftcleanrp_$ds.per_doc.csv"
  [[ $kind == nodiffclean && -f $sc/v2frozencleanrp_$ds.per_doc.csv ]] && compare "$ds test: without vs with diffusion loss  [A = no diffusion, B = HyRe]" \
      "$sc/v2nodiffcleanrp_$ds.per_doc.csv" "$sc/v2frozencleanrp_$ds.per_doc.csv"
  [[ $kind == nodiff && -f $sc/v2frozenrp_$ds.per_doc.csv ]] && compare "$ds test: without vs with diffusion loss  [A = no diffusion, B = HyRe]" \
      "$sc/v2nodiffrp_$ds.per_doc.csv" "$sc/v2frozenrp_$ds.per_doc.csv"
  [[ $kind == nodiff* ]] && for led in ledftrp ledftcleanrp; do [[ -f $sc/${led}_$ds.per_doc.csv ]] && compare "$ds test: no diffusion vs LED-ft  [A = no diffusion]" \
      "$sc/${run}_$ds.per_doc.csv" "$sc/${led}_$ds.per_doc.csv"; done
  report "\nmean generated words (test): $kind $(python -c "import json,sys;print(json.load(open(sys.argv[1])).get('mean_gen_words'))" "$sc/${run}_$ds.json" 2>/dev/null), LED $(python -c "import json,sys;print(json.load(open(sys.argv[1])).get('mean_gen_words'))" "$sc/base16krp_$ds.json" 2>/dev/null)"
}

run_track() {
  local ds=${1%_*} kind=${1##*_}
  [[ -n ${VARGS[$kind]:-} ]] && track "$ds" "$kind" || log "unknown track $1"
  log "track $1 finished"
}

exec 9>"$OUT/state/pipeline_$PIPE_TAG.lock"; flock -n 9 || { echo "19_pipeline_clean.sh ($PIPE_TAG) is already running"; exit 1; }
report "\n# Pipeline clean started $(date '+%F %T') on $(hostname), GPUs: ${GPUS[*]}, tracks: $TRACKS\n"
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
report "\n# Pipeline clean finished $(date '+%F %T')\n"
log "all tracks finished; report: $REPORT"
