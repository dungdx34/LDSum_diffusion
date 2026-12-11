#!/usr/bin/env bash
# =====================================================================================================
# 13_pipeline_r3.sh — the experiments the 2nd-round reviewers still require (resubmission = last chance):
#
#   <ds>_ledft    R4 "LED-large trained under identical budget": LED decoder fine-tuned further with the SAME
#                 data, steps (1500 x 24 docs), encoder (frozen), input path and checkpoint selection as HyRe,
#                 no prefix; two learning rates (1e-5, 3e-5), the better one on VALIDATION is tested
#   <ds>_static   R4 control (b) "learned-prefix baseline of equal capacity": same plan modules and parameter
#                 count, same 32 prefix vectors, same losses, but input-independent (no source, no retrieval)
#                 [control (a) "only the auxiliary regression loss" = the nodiff ablation, already run]
#   <ds>_long     R4/R5 ">20K tokens": documents read in full (up to 64K tokens, windowed encoding), memory over
#                 the whole document vs memory over the first 16K (as trained) vs no memory, on every test
#                 document LONGER than 16K tokens; frozen (16K decoder) and w4k (4K decoder) checkpoints
#   <ds>_eff      R4/R5 efficiency: latency, peak memory, throughput, encoder/plan/decode breakdown by input
#                 length (2K..32K), ours vs LED-large (and LED cut to 4K vs ours with a 4K decoder window)
#
# Needs the checkpoints of 12_pipeline_rp.sh (frozen_rp, frozen_w4k_rp; their validation sweeps are reused).
# Same engine (run/pipe_lib.sh): resumable, OOM retry with half batch, own lock, own report file.
#
#   GPU_LIST="0 1" nohup bash run/13_pipeline_r3.sh > $OUT/pipeline_r3.out 2>&1 &
#   other docker:  PIPE_TAG=r3b GPU_LIST="0" TRACKS="govreport_ledft govreport_static" nohup bash run/13_pipeline_r3.sh > $OUT/pipeline_r3b.out 2>&1 &
#   report:        $OUT/PIPELINE_REPORT_R3.md
#   *_eff tracks measure time: run them on a GPU nothing else uses (they are last in the default order).
# =====================================================================================================
source "$(dirname "$0")/common.sh"
REPORT=$OUT/PIPELINE_REPORT_R3.md
source "$(dirname "$0")/pipe_lib.sh"
TRACKS=${TRACKS:-"booksum_ledft govreport_ledft booksum_static govreport_static booksum_long govreport_long booksum_eff"}
PIPE_TAG=${PIPE_TAG:-r3}
LONG_LEN=${LONG_LEN:-65536}
LONG_BATCH=${LONG_BATCH:-4}
LEDFT_LRS=${LEDFT_LRS:-"1e-5 3e-5"}

compare_buckets() {   # compare_buckets TITLE A_CSV B_CSV "lo hi" "lo hi" ...
  local t=$1 a=$2 b=$3 tmp; shift 3; tmp=$(mktemp)
  if [[ -f $a && -f $b ]]; then
    { echo -e "\n### $t\n\`\`\`"
      python "$S/bootstrap.py" --a "$a" --b "$b" --align idx --name_a A --name_b B 2>&1
      for rng in "$@"; do
        set -- $rng
        python "$S/bootstrap.py" --a "$a" --b "$b" --align idx --name_a A --name_b B --min_src "$1" --max_src "$2" 2>&1
      done
      echo '```'; } > "$tmp"
  else
    echo -e "\n### $t\nmissing: $a or $b\n" > "$tmp"
  fi
  { flock 8; cat "$tmp" >> "$REPORT"; } 8>>"$REPORT.lock"
  rm -f "$tmp"
}

best_frozen() {   # best_frozen DS VARIANT -> checkpoint selected on validation (sweep of 12_pipeline_rp.sh, reused)
  sweep_and_pick "$1" "$2"
}

# ------------------------------------------------------------------ R4: LED with the same budget
track_ledft() {   # LEDFT_SUFFIX/LEDFT_EXTRA: e.g. "clean" / "--clean_targets 1"; LEDFT_A: the HyRe run to compare with
  local ds=$1 pairs=() lr v sfx=${LEDFT_SUFFIX:-} hy=${LEDFT_A:-v2frozenrp}
  for lr in $LEDFT_LRS; do
    v=ledft${sfx}_lr${lr}_rp
    # shellcheck disable=SC2086
    train "$ds" "$v" --prefix none --dec_mode full --dec_lr "$lr" --repack 1 ${LEDFT_EXTRA:-} || continue
    sweep_and_pick "$ds" "$v" > /dev/null || continue
    pairs+=("$OUT/sweep/${ds}_pl_$v=$OUT/train_v2/${ds}_$v")
  done
  [[ ${#pairs[@]} -gt 0 ]] || { report "- $ds ledft$sfx: no run finished"; return; }
  local best; best=$(python "$S/v2/best_of.py" "${pairs[@]}" 2>"$OUT/logs/best_of_${ds}_ledft$sfx.txt") || return
  report "\n## $ds, LED decoder fine-tuned further, same budget (R4) $sfx\nselected on validation: \`$best\`\n\`\`\`\n$(cat "$OUT/logs/best_of_${ds}_ledft$sfx.txt")\n\`\`\`"
  decode_test "$ds" "ledft${sfx}rp" infer_no_ddim.py --ckpt "$best"
  local sc=$OUT/scores lf=ledft${sfx}rp
  compare "$ds test: $hy vs LED fine-tuned further with the same budget  [A = $hy, B = $lf]" \
    "$sc/${hy}_$ds.per_doc.csv" "$sc/${lf}_$ds.per_doc.csv"
  compare "$ds test: $lf vs LED-init  [A = $lf]" "$sc/${lf}_$ds.per_doc.csv" "$sc/base16krp_$ds.per_doc.csv"
  [[ $ds == booksum && -z $sfx ]] && compare "$ds test: HyRe without diffusion loss vs LED-ft  [A = nodiff, B = LED-ft]" \
    "$sc/v2frozennodiffrp_$ds.per_doc.csv" "$sc/ledftrp_$ds.per_doc.csv"
  [[ -f $sc/v2w4krp_$ds.per_doc.csv ]] && compare "$ds test: 4K window + memory vs LED-ft (16K)  [A = 4K + memory]" "$sc/v2w4krp_$ds.per_doc.csv" "$sc/${lf}_$ds.per_doc.csv"
  return 0
}

# ------------------------------------------------------------------ R4 (b): input-independent prefix
track_static() {
  local ds=$1 v=static_rp
  train "$ds" "$v" --prefix static --dec_mode frozen --repack 1 || return
  local best; best=$(sweep_and_pick "$ds" "$v") || { report "- $ds $v: no checkpoint selected"; return; }
  report "\n## $ds, input-independent learned prefix, same modules/parameters (R4 control b)\nselected on validation: \`$best\`\n\n\`\`\`\n$(cat "$OUT/sweep/${ds}_pl_$v/SWEEP.md")\n\`\`\`"
  decode_test "$ds" v2staticrp infer_no_ddim.py --ckpt "$best"
  local sc=$OUT/scores
  compare "$ds test: source memory plan vs input-independent prefix  [A = HyRe, B = static]" \
    "$sc/v2frozenrp_$ds.per_doc.csv" "$sc/v2staticrp_$ds.per_doc.csv"
  compare "$ds test: input-independent prefix vs no prefix (LED-init)  [A = static]" \
    "$sc/v2staticrp_$ds.per_doc.csv" "$sc/base16krp_$ds.per_doc.csv"
}

# ------------------------------------------------------------------ R4/R5: documents longer than 16K
long_run() {   # long_run DS TAG CKPT  -> scores long<TAG><system>_DS
  local ds=$1 tag=$2 ck=$3 o=$OUT/outputs/long_${2}_$1
  step "long_${ds}_$tag" "${PROJ[$ds]}" python "$S/infer_long.py" --ckpt "$ck" --split test --long_len "$LONG_LEN" \
      --batch_size "$LONG_BATCH" --out "$o" || return 1
  local s
  for s in $(python -c "import json,sys;print(' '.join(json.load(open(sys.argv[1]))['systems']))" "$o/long_info.json"); do
    [[ -f $OUT/scores/long${tag}${s}_$ds.json ]] && continue
    step "score_long${tag}${s}_$ds" "$S" python "$S/rescore.py" --inputs "$o/$s/outputs.jsonl" --name "long${tag}${s}_$ds" \
        --out "$OUT/scores/long${tag}${s}_$ds" --raw_refs "$(refs "$ds" test)" "${BSA[@]}"
  done
  report "\n### $ds, documents > 16K tokens, checkpoint $tag\n\`\`\`\n$(python -c "import json,sys;d=json.load(open(sys.argv[1]));print(json.dumps({k:d[k] for k in ['n_docs_read','n_long_docs','src_len','dec_window','top_k','seconds_per_doc']},indent=1))" "$o/long_info.json")\n\`\`\`"
}

track_long() {
  local ds=$1 sc=$OUT/scores B=("16385 20480" "20480 32768" "32768 1000000000")
  local ck; ck=$(best_frozen "$ds" frozen_rp) && long_run "$ds" f16 "$ck" && {
    report "\n## $ds: inputs longer than 16K, decoder reads the first 16K (R4/R5)"
    compare_buckets "$ds >16K: memory over the WHOLE document vs memory over the first 16K (as trained)  [A = whole]" \
      "$sc/longf16memall_$ds.per_doc.csv" "$sc/longf16mem16384_$ds.per_doc.csv" "${B[@]}"
    compare_buckets "$ds >16K: memory over the whole document vs no memory (= LED reading 16K)  [A = whole]" \
      "$sc/longf16memall_$ds.per_doc.csv" "$sc/longf16none_$ds.per_doc.csv" "${B[@]}"
    compare_buckets "$ds >16K: memory over the first 16K vs no memory  [A = mem 16K]" \
      "$sc/longf16mem16384_$ds.per_doc.csv" "$sc/longf16none_$ds.per_doc.csv" "${B[@]}"
  }
  ck=$(best_frozen "$ds" frozen_w4k_rp) && long_run "$ds" w4k "$ck" && {
    report "\n## $ds: inputs longer than 16K, decoder reads the first 4K"
    compare_buckets "$ds >16K, 4K decoder: memory over the whole document vs memory over the first 16K (as trained)  [A = whole]" \
      "$sc/longw4kmemall_$ds.per_doc.csv" "$sc/longw4kmem16384_$ds.per_doc.csv" "${B[@]}"
    compare_buckets "$ds >16K, 4K decoder: memory over the whole document vs no memory  [A = whole]" \
      "$sc/longw4kmemall_$ds.per_doc.csv" "$sc/longw4knone_$ds.per_doc.csv" "${B[@]}"
    compare_buckets "$ds >16K: 4K decoder + memory over the whole document vs LED reading 16K  [A = 4K + whole memory]" \
      "$sc/longw4kmemall_$ds.per_doc.csv" "$sc/longf16none_$ds.per_doc.csv" "${B[@]}"
  }
}

# ------------------------------------------------------------------ R4/R5: measured cost
track_eff() {
  local ds=$1 v ck
  for v in ${EFF_VARIANTS:-frozen_rp frozen_w4k_rp}; do
    ck=$(best_frozen "$ds" "$v") || continue
    local o=$OUT/analysis/eff_${ds}_$v
    step "eff_${ds}_$v" "${PROJ[$ds]}" python "$S/profile_v2.py" --ckpt "$ck" --split test \
        --lengths 2048 4096 8192 16384 32768 --n_per_len 20 --throughput_bs 8 --long_len "$LONG_LEN" --out "$o" || continue
    report "\n## $ds: inference cost, checkpoint $v (R4/R5)\n$(cat "$o/EFFICIENCY.md")"
  done
}

run_track() {
  case $1 in
    *_ledft) track_ledft "${1%_ledft}" ;;
    *_static) track_static "${1%_static}" ;;
    *_long) track_long "${1%_long}" ;;
    *_eff) track_eff "${1%_eff}" ;;
    *) log "unknown track $1" ;;
  esac
  log "track $1 finished"
}

exec 9>"$OUT/state/pipeline_$PIPE_TAG.lock"; flock -n 9 || { echo "13_pipeline_r3.sh ($PIPE_TAG) is already running"; exit 1; }
report "\n# Pipeline r3 started $(date '+%F %T') on $(hostname), GPUs: ${GPUS[*]}, tracks: $TRACKS\n"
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
report "\n# Pipeline r3 finished $(date '+%F %T')\n"
log "all tracks finished; report: $REPORT"
