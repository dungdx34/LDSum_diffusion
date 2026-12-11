#!/usr/bin/env bash
# 20_long_variant.sh — the >16K-token experiment (13_pipeline_r3.sh track_long) for ANY trained variant, e.g. the
# gated model: documents read in full (up to LONG_LEN tokens), memory over the whole document vs over the first
# 16K (as trained) vs no memory, on every test document longer than 16K. Report: $OUT/PIPELINE_REPORT_R3.md
#   PIPE_TAG=long_g GPU_LIST=0 TRACKS="booksum_gated_rp govreport_gated_rp arxiv_gated_rp" bash run/20_long_variant.sh
source "$(dirname "$0")/common.sh"
REPORT=$OUT/PIPELINE_REPORT_R3.md
source "$(dirname "$0")/pipe_lib.sh"
PIPE_TAG=${PIPE_TAG:-longv}
TRACKS=${TRACKS:-"booksum_gated_rp govreport_gated_rp"}
LONG_LEN=${LONG_LEN:-65536}; LONG_BATCH=${LONG_BATCH:-4}

compare_buckets() {
  local t=$1 a=$2 b=$3 tmp; shift 3; tmp=$(mktemp)
  if [[ -f $a && -f $b ]]; then
    { echo -e "\n### $t\n\`\`\`"
      python "$S/bootstrap.py" --a "$a" --b "$b" --align idx --name_a A --name_b B 2>&1
      for rng in "$@"; do set -- $rng
        python "$S/bootstrap.py" --a "$a" --b "$b" --align idx --name_a A --name_b B --min_src "$1" --max_src "$2" 2>&1; done
      echo '```'; } > "$tmp"
  else echo -e "\n### $t\nmissing: $a or $b\n" > "$tmp"; fi
  { flock 8; cat "$tmp" >> "$REPORT"; } 8>>"$REPORT.lock"; rm -f "$tmp"
}

track() {   # track DS VARIANT
  local ds=$1 v=$2 tag ck o sc=$OUT/scores s
  tag=$(echo "$v" | tr -cd 'a-z0-9')                       # e.g. gatedrp
  ck=$(sweep_and_pick "$ds" "$v") || { report "- long $ds $v: no checkpoint"; return; }
  o=$OUT/outputs/long_${tag}_$ds
  step "long_${ds}_$tag" "${PROJ[$ds]}" python "$S/infer_long.py" --ckpt "$ck" --split test --long_len "$LONG_LEN" \
      --batch_size "$LONG_BATCH" --out "$o" || return
  for s in $(python -c "import json,sys;print(' '.join(json.load(open(sys.argv[1]))['systems']))" "$o/long_info.json"); do
    [[ -f $sc/long${tag}${s}_$ds.json ]] && continue
    step "score_long${tag}${s}_$ds" "$S" python "$S/rescore.py" --inputs "$o/$s/outputs.jsonl" --name "long${tag}${s}_$ds" \
        --out "$sc/long${tag}${s}_$ds" --raw_refs "$(refs "$ds" test)" "${BSA[@]}"
  done
  local B=("16385 20480" "20480 32768" "32768 1000000000")
  report "\n## $ds: inputs longer than 16K, variant $v\n\`\`\`\n$(python -c "import json,sys;d=json.load(open(sys.argv[1]));print(json.dumps({k:d[k] for k in ['n_docs_read','n_long_docs','src_len','dec_window','top_k','seconds_per_doc']},indent=1))" "$o/long_info.json")\n\`\`\`"
  compare_buckets "$ds >16K ($v): memory over the WHOLE document vs first 16K  [A = whole]" "$sc/long${tag}memall_$ds.per_doc.csv" "$sc/long${tag}mem16384_$ds.per_doc.csv" "${B[@]}"
  compare_buckets "$ds >16K ($v): memory over the whole document vs no memory (= LED 16K)  [A = whole]" "$sc/long${tag}memall_$ds.per_doc.csv" "$sc/long${tag}none_$ds.per_doc.csv" "${B[@]}"
  compare_buckets "$ds >16K ($v): memory over the first 16K vs no memory  [A = mem 16K]" "$sc/long${tag}mem16384_$ds.per_doc.csv" "$sc/long${tag}none_$ds.per_doc.csv" "${B[@]}"
}

exec 9>"$OUT/state/pipeline_$PIPE_TAG.lock"; flock -n 9 || { echo "20_long_variant.sh ($PIPE_TAG) is already running"; exit 1; }
GPU=${GPUS[0]}
for t in $TRACKS; do ds=${t%%_*}; v=${t#*_}; log "GPU $GPU: long $ds $v"; track "$ds" "$v"; done
log "all tracks finished"
