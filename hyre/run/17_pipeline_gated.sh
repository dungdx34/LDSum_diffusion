#!/usr/bin/env bash
# =====================================================================================================
# 17_pipeline_gated.sh — gated memory prefix (hyre_v2 prefix="gated"):
#   the plan's 32 vectors are NOT concatenated to the source states read by LED's cross-attention (which
#   perturbs the frozen decoder's attention over the source: the likely cause of the losses on PubMed/arXiv,
#   not explained by length). Each decoder layer gets an extra cross-attention over the prefix, added as
#   tanh(alpha_l) * attn(LN(h), prefix), alpha_l = 0 at start -> the model starts as exactly the LED and only
#   opens a gate if that lowers the loss. Decoder frozen, no diffusion loss (the nodiff ablation was better),
#   plan regression kept; same data, steps, batch, selection on validation as every other variant.
#
#   <ds>_gated: train gated_rp -> validation sweep -> test -> bootstrap vs LED-init, LED-ft, ungated HyRe
#               + the learned gates tanh(alpha_l) of the selected checkpoint
#
#   PIPE_TAG=g_100g GPU_LIST="0" TRAIN_MICRO=4 TRAIN_ACCUM=6 TRACKS="pubmed_gated booksum_gated" nohup bash run/17_pipeline_gated.sh > $OUT/pipeline_g_100g.out 2>&1 &
#   PIPE_TAG=g_73g  GPU_LIST="0" TRAIN_MICRO=4 TRAIN_ACCUM=6 TRACKS="arxiv_gated govreport_gated" nohup bash run/17_pipeline_gated.sh > $OUT/pipeline_g_73g.out 2>&1 &
#   report: $OUT/PIPELINE_REPORT_GATED.md
# =====================================================================================================
source "$(dirname "$0")/common.sh"
REPORT=$OUT/PIPELINE_REPORT_GATED.md
source "$(dirname "$0")/pipe_lib.sh"
PIPE_TAG=${PIPE_TAG:-gated}
TRACKS=${TRACKS:-"pubmed_gated arxiv_gated booksum_gated govreport_gated"}
GATED_ARGS=${GATED_ARGS:-"--prefix gated --dec_mode frozen --repack 1 --lambda_diff 0"}

gates() {   # gates CKPT -> tanh(alpha) per decoder layer
  python - "$1" <<'PY'
import sys, torch
sd = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
g = sorted((k, float(torch.tanh(v.float()).item())) for k, v in sd.items() if k.endswith("encoder_attn.alpha"))
print("tanh(alpha) per decoder layer: " + ", ".join(f"{x:+.3f}" for _, x in g) if g else "no gate parameters found")
PY
}

track_gated() {
  local ds=$1 v=gated_rp
  # shellcheck disable=SC2086
  train "$ds" "$v" $GATED_ARGS || return
  local best; best=$(sweep_and_pick "$ds" "$v") || { report "- $ds $v: no checkpoint selected"; return; }
  report "\n## $ds, GATED memory prefix\nselected on validation: \`$best\`\n$(gates "$best" 2>&1)\n\n\`\`\`\n$(cat "$OUT/sweep/${ds}_pl_$v/SWEEP.md")\n\`\`\`"
  decode_test "$ds" v2gatedrp infer_no_ddim.py --ckpt "$best"
  local sc=$OUT/scores
  compare "$ds test: GATED HyRe vs LED-init  [A = gated]" "$sc/v2gatedrp_$ds.per_doc.csv" "$sc/base16krp_$ds.per_doc.csv"
  [[ -f $sc/ledftrp_$ds.per_doc.csv ]] && compare "$ds test: GATED HyRe vs LED fine-tuned with the same budget  [A = gated]" \
      "$sc/v2gatedrp_$ds.per_doc.csv" "$sc/ledftrp_$ds.per_doc.csv"
  compare "$ds test: GATED vs ungated (concatenated) prefix  [A = gated, B = ungated]" \
      "$sc/v2gatedrp_$ds.per_doc.csv" "$sc/v2frozenrp_$ds.per_doc.csv"
  [[ -f $sc/v2staticrp_$ds.per_doc.csv ]] && compare "$ds test: GATED vs input-independent prefix  [A = gated, B = static]" \
      "$sc/v2gatedrp_$ds.per_doc.csv" "$sc/v2staticrp_$ds.per_doc.csv"
  report "\nmean generated words (test): gated $(python -c "import json,sys;print(json.load(open(sys.argv[1])).get('mean_gen_words'))" "$sc/v2gatedrp_$ds.json" 2>/dev/null), LED $(python -c "import json,sys;print(json.load(open(sys.argv[1])).get('mean_gen_words'))" "$sc/base16krp_$ds.json" 2>/dev/null)"
}

run_track() {
  case $1 in
    *_gated) track_gated "${1%_gated}" ;;
    *) log "unknown track $1" ;;
  esac
  log "track $1 finished"
}

exec 9>"$OUT/state/pipeline_$PIPE_TAG.lock"; flock -n 9 || { echo "17_pipeline_gated.sh ($PIPE_TAG) is already running"; exit 1; }
report "\n# Pipeline gated started $(date '+%F %T') on $(hostname), GPUs: ${GPUS[*]}, tracks: $TRACKS, args: $GATED_ARGS\n"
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
report "\n# Pipeline gated finished $(date '+%F %T')\n"
log "all tracks finished; report: $REPORT"
