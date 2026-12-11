#!/usr/bin/env bash
# =====================================================================================================
# 14_pipeline_llm.sh — (1) fine-tuned small LLM baselines (R4: "add fine-tuned small LLMs (e.g. Qwen3-0.6B/4B)";
# R5-3: no zero-shot vs fine-tuned, every prompt / truncation / decoding setting documented) and
# (2) faithfulness to the source (R4: "no factuality metric (e.g. AlignScore, SummaC)") for every system.
#
# Tracks:
#   llm_<name>_<ds>   fine-tune <name> (LLM_MODELS) on <ds> -> validation sweep over its checkpoints (decoding
#                     preset "hyre" = LED/HyRe settings) -> best checkpoint also with preset "plain" -> best
#                     (checkpoint, preset) on VALIDATION -> test -> same ROUGE/BERTScore -> bootstrap vs HyRe / LED
#   fact_<ds>         AlignScore + SummaC-ZS of every finished test run in FACT_RUNS (same source, same settings),
#                     bootstrap HyRe vs each
# Same engine (run/pipe_lib.sh), resumable, own lock; report: $OUT/PIPELINE_REPORT_LLM.md
#
# Set the local model paths (the server is offline), e.g.
#   export LLM_MODELS="qwen3-0.6b=/workspace/.../Qwen3-0.6B qwen3-1.7b=/workspace/.../Qwen3-1.7B"
#   export ALIGN_CKPT=/workspace/.../AlignScore-large.ckpt ALIGN_BASE=/workspace/.../roberta-large
#   export NLI_MODEL=/workspace/.../albert-xlarge-vitaminc-mnli
#   GPU_LIST="0 1" nohup bash run/14_pipeline_llm.sh > $OUT/pipeline_llm.out 2>&1 &
#   (run fact_<ds> after the other test runs exist:  TRACKS="fact_booksum fact_govreport" PIPE_TAG=fact bash ...)
# =====================================================================================================
source "$(dirname "$0")/common.sh"
REPORT=$OUT/PIPELINE_REPORT_LLM.md
source "$(dirname "$0")/pipe_lib.sh"
PIPE_TAG=${PIPE_TAG:-llm}
LLM_MODELS=${LLM_MODELS:-""}
LLM_DATASETS=${LLM_DATASETS:-"booksum govreport"}
LLM_EPOCHS=${LLM_EPOCHS:-2}; LLM_LR=${LLM_LR:-2e-5}; LLM_ACCUM=${LLM_ACCUM:-16}
LLM_MAX_TRAIN=${LLM_MAX_TRAIN:-0}   # >0: use only the first N training documents (e.g. 36000 = the HyRe budget)
LLM_MAX_SRC=${LLM_MAX_SRC:-16384}
LLM_IBATCH=${LLM_IBATCH:-4}
FACT_RUNS=${FACT_RUNS:-"v2frozenrp base16krp ledftrp v2frozennodiffrp v2w4krp"}
ALIGN_CKPT=${ALIGN_CKPT:-""}; ALIGN_BASE=${ALIGN_BASE:-""}; NLI_MODEL=${NLI_MODEL:-""}
declare -A LLM_PATH=()
for kv in $LLM_MODELS; do LLM_PATH[${kv%%=*}]=${kv#*=}; done
if [[ -z ${TRACKS:-} ]]; then
  TRACKS=""
  for m in "${!LLM_PATH[@]}"; do for ds in $LLM_DATASETS; do TRACKS+=" llm_${m}_$ds"; done; done
fi
mkdir -p "$OUT/llm"

raw_train() {   # train file = the test file's folder, train.<ext>
  local t=${RAW_TEST[$1]}; echo "$(dirname "$t")/train.${t##*.}"
}

compare_metrics() {   # compare_metrics TITLE A_CSV B_CSV METRICS...
  local t=$1 a=$2 b=$3 tmp; shift 3; tmp=$(mktemp)
  if [[ -f $a && -f $b ]]; then
    { echo -e "\n### $t\n\`\`\`"; python "$S/bootstrap.py" --a "$a" --b "$b" --align idx --metrics "$@" 2>&1; echo '```'; } > "$tmp"
  else
    echo -e "\n### $t\nmissing: $a or $b\n" > "$tmp"
  fi
  { flock 8; cat "$tmp" >> "$REPORT"; } 8>>"$REPORT.lock"; rm -f "$tmp"
}

llm_valid() {   # llm_valid DS NAME CKPT_DIR TAG PRESET
  local ds=$1 m=$2 ck=$3 tag=$4 pr=$5 w=$OUT/sweep/llm_${2}_$1
  mkdir -p "$w"
  step "llmval_${m}_${ds}_$tag" "$S" python "$S/llm/llm_infer.py" --model "$ck" --dataset "$ds" --input "${RAW_VALID[$ds]}" \
      --out "$w/$tag" --stride 5 --max_docs 200 --max_src "$LLM_MAX_SRC" --decoding "$pr" --batch_size "$LLM_IBATCH" || return 1
  [[ -f $w/$tag.score.json ]] && return 0
  step "llmvalscore_${m}_${ds}_$tag" "$S" python "$S/rescore.py" --inputs "$w/$tag/outputs.jsonl" --name "$tag" \
      --out "$w/$tag.score" "${BSA[@]}"
}

best_llm() {   # best_llm SWEEPDIR -> "<checkpoint step> <preset>" with the best mean(R1, R2, RLsum)
  python - "$1" <<'PY'
import glob, json, os, sys
best = None
for f in glob.glob(os.path.join(sys.argv[1], "*.score.json")):
    tag = os.path.basename(f)[: -len(".score.json")]
    s = json.load(open(f))["scores"]; m = (s["rouge1"] + s["rouge2"] + s["rougeLsum"]) / 3
    print(f"{tag}: {m:.3f}", file=sys.stderr)
    if best is None or m > best[0]:
        best = (m, tag)
if best is None:
    sys.exit(1)
print(best[1].replace("_", " "))
PY
}

track_llm() {   # track_llm NAME DS
  local m=$1 ds=$2 base=${LLM_PATH[$1]} o=$OUT/llm/${1}_$2
  [[ -d $base ]] || { report "- llm $m: model folder '$base' not found (LLM_MODELS)"; return; }
  local tr; tr=$(raw_train "$ds")
  [[ -f $tr ]] || { report "- llm $m $ds: train file $tr not found"; return; }
  if [[ ! -f $o/DONE ]]; then
    step "llmsft_${m}_$ds" "$S" python "$S/llm/llm_sft.py" --model "$base" --dataset "$ds" --train "$tr" --out "$o" \
        --epochs "$LLM_EPOCHS" --lr "$LLM_LR" --micro 1 --accum "$LLM_ACCUM" --max_src "$LLM_MAX_SRC" \
        --max_train_docs "$LLM_MAX_TRAIN" || return
  fi
  local ck s
  for ck in "$o"/checkpoint-*; do
    [[ -d $ck ]] || continue
    s=$(printf %06d "${ck##*-}")
    llm_valid "$ds" "$m" "$ck" "${s}_hyre" hyre
  done
  local w=$OUT/sweep/llm_${m}_$ds b; b=$(best_llm "$w" 2>/dev/null) || { report "- llm $m $ds: no validation score"; return; }
  set -- $b
  llm_valid "$ds" "$m" "$o/checkpoint-$((10#$1))" "${1}_plain" plain
  b=$(best_llm "$w" 2>"$OUT/logs/best_llm_${m}_$ds.txt"); set -- $b
  local best_ck=$o/checkpoint-$((10#$1)) preset=$2 n=${m}_$ds
  report "\n## $ds, fine-tuned $m\nselected on validation: \`$best_ck\`, decoding preset \`$preset\`\n\`\`\`\n$(cat "$OUT/logs/best_llm_${m}_$ds.txt")\n\`\`\`"
  step "test_$n" "$S" python "$S/llm/llm_infer.py" --model "$best_ck" --dataset "$ds" --input "${RAW_TEST[$ds]}" \
      --out "$OUT/outputs/$n" --max_src "$LLM_MAX_SRC" --decoding "$preset" --batch_size "$LLM_IBATCH" || return
  [[ -f $OUT/scores/$n.json ]] || step "score_$n" "$S" python "$S/rescore.py" --inputs "$OUT/outputs/$n/outputs.jsonl" \
      --name "$n" --out "$OUT/scores/$n" "${BSA[@]}"
  report "\nprotocol (verbatim, from config.json):\n\`\`\`\n$(python -c "
import json,sys; c=json.load(open(sys.argv[1])); f=c.get('fine_tuning',{})
print(json.dumps({'protocol':c['protocol'],'decoding':c['generate_kwargs'],'share_truncated_test':c['share_truncated'],
 'seconds_per_doc':c['seconds_per_doc'],'fine_tuning':{k:f.get(k) for k in ['base_model','n_train_docs','optimizer_steps','effective_batch_docs','warmup_steps','schedule','precision','params_M','step']},
 'lr':f.get('args',{}).get('lr'),'epochs':f.get('args',{}).get('epochs'),'max_tgt_train':f.get('args',{}).get('max_tgt')},indent=1))" "$OUT/outputs/$n/config.json")\n\`\`\`"
  local sc=$OUT/scores
  compare "$ds test: HyRe vs fine-tuned $m  [A = HyRe, B = $m]" "$sc/v2frozenrp_$ds.per_doc.csv" "$sc/$n.per_doc.csv"
  compare "$ds test: LED-init vs fine-tuned $m  [A = LED, B = $m]" "$sc/base16krp_$ds.per_doc.csv" "$sc/$n.per_doc.csv"
}

track_fact() {   # track_fact DS
  local ds=$1 r runs=$FACT_RUNS sc=$OUT/scores
  for m in "${!LLM_PATH[@]}"; do runs+=" $m"; done
  [[ -n $ALIGN_CKPT && -n $ALIGN_BASE && -n $NLI_MODEL ]] || { report "- fact $ds: set ALIGN_CKPT, ALIGN_BASE, NLI_MODEL"; return; }
  report "\n## $ds: faithfulness to the source (AlignScore nli_sp, SummaC-ZS), full source text"
  for r in $runs; do
    local f=$OUT/outputs/${r}_$ds/outputs.jsonl
    [[ -f $f ]] || continue
    [[ -f $sc/fact_${r}_$ds.json ]] || step "fact_${r}_$ds" "$S" python "$S/factuality.py" --outputs "$f" \
        --source "${RAW_TEST[$ds]}" --out "$sc/fact_${r}_$ds" --align_ckpt "$ALIGN_CKPT" --align_base "$ALIGN_BASE" \
        --nli_model "$NLI_MODEL" --nltk_data "$NLTK" || continue
    report "- \`$r\`: $(python -c "import json,sys;print(json.load(open(sys.argv[1]))['scores'])" "$sc/fact_${r}_$ds.json")"
  done
  for r in $runs; do
    [[ $r == v2frozenrp ]] && continue
    compare_metrics "$ds faithfulness: HyRe vs $r  [A = HyRe]" "$sc/fact_v2frozenrp_$ds.per_doc.csv" "$sc/fact_${r}_$ds.per_doc.csv" \
      alignscore summac_zs
  done
}

run_track() {
  case $1 in
    llm_*) local x=${1#llm_}; track_llm "${x%_*}" "${x##*_}" ;;
    fact_*) track_fact "${1#fact_}" ;;
    *) log "unknown track $1" ;;
  esac
  log "track $1 finished"
}

[[ -n ${TRACKS// /} ]] || { echo "no tracks: set LLM_MODELS (name=path ...) or TRACKS"; exit 1; }
exec 9>"$OUT/state/pipeline_$PIPE_TAG.lock"; flock -n 9 || { echo "14_pipeline_llm.sh ($PIPE_TAG) is already running"; exit 1; }
report "\n# Pipeline llm started $(date '+%F %T') on $(hostname), GPUs: ${GPUS[*]}, tracks:$TRACKS\n"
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
report "\n# Pipeline llm finished $(date '+%F %T')\n"
log "all tracks finished; report: $REPORT"
