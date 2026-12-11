#!/usr/bin/env bash
# =====================================================================================================
# 11_pipeline_b.sh — second machine: same engine as 10_pipeline.sh, other tracks, own lock.
# Runs experiments of the revision unattended, resumable, with OOM retry.
#
#   cd <hyre_scripts>; GPU_LIST="0" nohup bash run/11_pipeline_b.sh > $OUT/pipeline_b.out 2>&1 &
#
# * Work is split into TRACKS; each track runs its steps one after another on one GPU, tracks run in
#   parallel (round-robin over GPU_LIST; several tracks on one GPU run one after another).
# * Every step has a state file in $OUT/state: finished steps are skipped, so after a crash / reboot /
#   preemption just run the same command again. A step that another process is running is waited for.
# * CUDA out-of-memory: the step is retried up to 3 times with half the batch (inference) or half
#   --micro and twice --accum (training: resumes from its last checkpoint). Other errors: 1 retry.
#   A step that still fails is marked failed; the steps that need its result are skipped, the rest go on.
# * Results: $OUT/PIPELINE_REPORT.md (bootstrap tests, length buckets, chosen checkpoints, failures).
#   Progress: tail -f $OUT/pipeline.out     Steps: ls $OUT/state | grep pl_
#
# A second machine can run other tracks at the same time with its own lock:
#   PIPE_TAG=b GPU_LIST="0" TRACKS="govreport_xattn_eval booksum_seed2 booksum_xattn" nohup bash run/10_pipeline.sh > $OUT/pipeline_b.out 2>&1 &
# Tracks (edit TRACKS below to drop or reorder):
#   booksum_w4k     train frozen_w4k -> valid sweep -> best ckpt -> test (memory) + test (same ckpt, no prefix)
#   govreport_w4k   same on Gov-Report
#   govreport_test  test of the frozen v2 checkpoint chosen on validation (step 750)
#   booksum_abl     ablations frozen_nodiff and frozen_noreason: train -> sweep -> test
#   pubmed / arxiv  frozen: train -> sweep (+ LED-init on valid) -> test v2 + LED-init
#   efficiency      measured latency / memory, LED-large vs HyRe-DDPM (BookSum checkpoint)
# =====================================================================================================
source "$(dirname "$0")/common.sh"
TRACKS=${TRACKS:-"govreport_xattn_eval booksum_seed2 booksum_xattn"}
PIPE_TAG=${PIPE_TAG:-b}
TRAIN_MICRO=${TRAIN_MICRO:-8}; TRAIN_ACCUM=${TRAIN_ACCUM:-3}; TRAIN_STEPS=${TRAIN_STEPS:-1500}
IBATCH=${IBATCH:-8}                       # inference batch size (beam 4, 16K inputs: 8 fits a B200)
SWEEP_CKPTS=${SWEEP_CKPTS:-"000500 001000 001500"}
REPORT=$OUT/PIPELINE_REPORT.md
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
read -r -a BSA <<< "$(bs_args 2>/dev/null)"
mkdir -p "$OUT/refs" "$OUT/sweep" "$OUT/train_v2"

log() { echo "[$(date "+%F %T")] $*" >&2; }
report() { { flock 8; echo -e "$*" >> "$REPORT"; } 8>>"$REPORT.lock"; }

# ------------------------------------------------------------------ one step, with state + retries
# step NAME DIR CMD...   (runs synchronously on $GPU; returns 0 if done)
step() {
  local name=pl_$1 dir=$2; shift 2
  local st=$OUT/state lg=$OUT/logs/$name.log
  while [[ $(job_state "$name") == running ]]; do log "wait  $name (running elsewhere)"; sleep 300; done
  [[ $(job_state "$name") == done ]] && { log "skip  $name (done)"; return 0; }
  local cmd=("$@") oom=0 other=0 rc
  while true; do
    log "start $name on GPU $GPU: ${cmd[*]:0:6} ..."
    echo "$(hostname) $$ $(date '+%F %T') GPU=$GPU" > "$st/$name.running"
    ( cd "$dir" && export HYRE_REPO="$dir" PYTHONPATH="$dir:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES=$GPU \
        && "${cmd[@]}" ) >> "$lg" 2>&1
    rc=$?
    rm -f "$st/$name.running"
    if [[ $rc -eq 0 ]]; then date '+%F %T' > "$st/$name.done"; rm -f "$st/$name.failed"; log "done  $name"; return 0; fi
    if tail -n 200 "$lg" | grep -qi "out of memory"; then
      oom=$((oom + 1)); [[ $oom -gt 3 ]] && break
      local i new=()
      for ((i = 0; i < ${#cmd[@]}; i++)); do
        case "${cmd[$i]}" in
          --batch_size) new+=("--batch_size" "$(( ${cmd[$((i+1))]} > 1 ? ${cmd[$((i+1))]} / 2 : 1 ))"); i=$((i+1));;
          --micro) new+=("--micro" "$(( ${cmd[$((i+1))]} > 1 ? ${cmd[$((i+1))]} / 2 : 1 ))"); i=$((i+1));;
          --accum) new+=("--accum" "$(( ${cmd[$((i+1))]} * 2 ))"); i=$((i+1));;
          *) new+=("${cmd[$i]}");;
        esac
      done
      cmd=("${new[@]}"); log "OOM   $name -> retry $oom with smaller batch"
      sleep 30
    else
      other=$((other + 1)); [[ $other -gt 1 ]] && break
      log "FAIL  $name (exit $rc) -> retry once in 60 s"; sleep 60
    fi
  done
  echo "exit $rc $(date '+%F %T')" > "$st/$name.failed"
  log "GIVE UP $name (see $lg)"; report "- **FAILED** \`$name\` (log: $lg)"
  return 1
}

# ------------------------------------------------------------------ building blocks
proj_valid_split() {   # validation split name = file name of the raw validation file (loaders open <split>.jsonl/.txt)
  local f=${RAW_VALID[$1]:-} v=""
  [[ -n $f ]] && v=$(basename "$f"); v=${v%.*}
  if [[ -z $v ]]; then
    v=$(grep -oP "get_dataloader_summ\(args, tokenizer, '\K\w+" "${PROJ[$1]}/main_fast.py" 2>/dev/null | sed -n 2p)
  fi
  echo "${v:-validation}"
}
proj_loader() {
  local l; l=$(grep -oP "^from \K\w+(?= import get_dataloader_summ)" "${PROJ[$1]}/main_fast.py" 2>/dev/null | head -1)
  echo "${l:-dataloading_mem_infer}"
}
refs() {   # refs DS valid|test -> path of the exported raw references
  local ds=$1 sp=$2 src f=$OUT/refs/${1}_$2.jsonl
  [[ $sp == test ]] && src=${RAW_TEST[$ds]} || src=${RAW_VALID[$ds]}
  [[ -f $f ]] || python "$S/export_refs.py" --input "$src" --out "$f" >/dev/null 2>&1
  echo "$f"
}

train() {   # train DS VARIANT EXTRA_ARGS...
  local ds=$1 v=$2; shift 2
  local o=$OUT/train_v2/${ds}_$v
  mkdir -p "$o"
  # same job name as run/08_train_v2.sh, so a run started there is waited for / reused
  local name=train_v2_${ds}_$v
  while [[ $(job_state "$name") == running ]]; do log "wait  $name (started by 08_train_v2.sh)"; sleep 300; done
  if [[ $(job_state "$name") == done || -f $o/ema_0.999_$(printf %06d "$TRAIN_STEPS").pt ]]; then
    log "skip  train $ds $v (done)"; return 0; fi
  step "train_${ds}_$v" "${PROJ[$ds]}" env PYTHONPATH="${PROJ[$ds]}" python "$S/v2/main_v2.py" \
    --base_args "$(dirname "${CKPT[$ds]}")/training_args.json" --out "$o" \
    --dataloader "$(proj_loader "$ds")" --valid_split "$(proj_valid_split "$ds")" \
    --micro "$TRAIN_MICRO" --accum "$TRAIN_ACCUM" --total_steps "$TRAIN_STEPS" "$@"
}

decode_valid() {   # decode_valid DS NAME_IN_SWEEP_DIR SWEEPDIR SCRIPT ARGS...
  local ds=$1 n=$2 w=$3 script=$4; shift 4
  local vs; vs=$(proj_valid_split "$ds")
  step "sweep_${ds}_$(basename "$w")_$n" "${PROJ[$ds]}" python "$S/$script" --split "$vs" --stride 5 --max_docs 200 \
      --batch_size "$IBATCH" --out "$w/$n" "$@" || return 1
  [[ -f $w/$n.score.json ]] && return 0
  step "sweepscore_${ds}_$(basename "$w")_$n" "$S" python "$S/rescore.py" --inputs "$w/$n/outputs.jsonl" --name "$n" \
      --out "$w/$n.score" --raw_refs "$(refs "$ds" valid)" "${BSA[@]}"
}

decode_test() {   # decode_test DS RUNNAME SCRIPT ARGS...   -> $OUT/scores/RUNNAME_DS.per_doc.csv
  local ds=$1 r=$2 script=$3; shift 3
  local n=${r}_$ds
  step "test_$n" "${PROJ[$ds]}" python "$S/$script" --split test --batch_size "$IBATCH" --out "$OUT/outputs/$n" "$@" || return 1
  [[ -f $OUT/scores/$n.json ]] && return 0
  step "score_$n" "$S" python "$S/rescore.py" --inputs "$OUT/outputs/$n/outputs.jsonl" --name "$n" \
      --out "$OUT/scores/$n" --raw_refs "$(refs "$ds" test)" "${BSA[@]}"
}

compare() {   # compare TITLE A_CSV B_CSV  -> bootstrap (all + length buckets) into the report
  local t=$1 a=$2 b=$3 tmp; tmp=$(mktemp)
  if [[ -f $a && -f $b ]]; then
    { echo -e "\n### $t\n\`\`\`"
      python "$S/bootstrap.py" --a "$a" --b "$b" --align idx --name_a A --name_b B 2>&1
      for rng in "0 4096" "4096 16384" "16384 1000000000"; do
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

sweep_and_pick() {   # sweep_and_pick DS VARIANT [extra infer args]  -> echoes best ckpt path
  local ds=$1 v=$2; shift 2
  local res=$OUT/train_v2/${ds}_$v w=$OUT/sweep/${ds}_pl_$v
  mkdir -p "$w"
  for s in $SWEEP_CKPTS; do
    [[ -f $res/ema_0.999_$s.pt ]] && decode_valid "$ds" "${s}_prefix" "$w" infer_no_ddim.py --ckpt "$res/ema_0.999_$s.pt" "$@"
  done
  python "$S/sweep_table.py" "$w" > "$w/SWEEP.md" 2>/dev/null
  local b; b=$(python "$S/v2/select_best.py" "$w") || return 1
  echo "$res/$b"
}

# ------------------------------------------------------------------ tracks
track_w4k() {   # track_w4k DS
  local ds=$1
  train "$ds" frozen_w4k --dec_mode frozen --direct_len 4096 || return
  local best; best=$(sweep_and_pick "$ds" frozen_w4k) || { report "- $ds w4k: no checkpoint selected"; return; }
  report "\n## $ds, decoder window 4K + memory over 16K\nselected on validation: \`$best\`\n\n\`\`\`\n$(cat "$OUT/sweep/${ds}_pl_frozen_w4k/SWEEP.md")\n\`\`\`"
  decode_test "$ds" v2w4k infer_no_ddim.py --ckpt "$best"
  decode_test "$ds" basew4k infer_no_ddim.py --ckpt "$best" --prefix_mode none      # same 4K window, no memory
  compare "$ds test: memory (4K window) vs no memory (4K window)  [A = memory]" \
    "$OUT/scores/v2w4k_$ds.per_doc.csv" "$OUT/scores/basew4k_$ds.per_doc.csv"
  compare "$ds test: memory (4K window) vs LED-init (full 16K)  [A = memory, 4K]" \
    "$OUT/scores/v2w4k_$ds.per_doc.csv" "$OUT/scores/led-init_$ds.per_doc.csv"
}

track_govreport_test() {
  local ds=govreport c=$OUT/train_v2/govreport_frozen/ema_0.999_000750.pt
  [[ -f $c ]] || { report "- govreport_test: $c not found"; return; }
  decode_test "$ds" v2frozen infer_no_ddim.py --ckpt "$c"
  compare "govreport test: HyRe-DDPM (frozen, step 750) vs LED-init  [A = HyRe]" \
    "$OUT/scores/v2frozen_$ds.per_doc.csv" "$OUT/scores/led-init_$ds.per_doc.csv"
}

track_booksum_abl() {
  local ds=booksum
  for v in frozen_nodiff frozen_noreason; do
    local extra=(--dec_mode frozen); [[ $v == frozen_nodiff ]] && extra+=(--lambda_diff 0) || extra+=(--lambda_reason 0)
    train "$ds" "$v" "${extra[@]}" || continue
    local best; best=$(sweep_and_pick "$ds" "$v") || { report "- $ds $v: no checkpoint selected"; continue; }
    report "\n## $ds ablation $v\nselected on validation: \`$best\`\n\n\`\`\`\n$(cat "$OUT/sweep/${ds}_pl_$v/SWEEP.md")\n\`\`\`"
    decode_test "$ds" "v2${v//_/}" infer_no_ddim.py --ckpt "$best"
    compare "$ds test: $v vs LED-init  [A = $v]" "$OUT/scores/v2${v//_/}_$ds.per_doc.csv" "$OUT/scores/led-init_$ds.per_doc.csv"
    compare "$ds test: $v vs full HyRe-DDPM  [A = $v, B = full]" "$OUT/scores/v2${v//_/}_$ds.per_doc.csv" "$OUT/scores/v2frozen_$ds.per_doc.csv"
  done
}

track_frozen_dataset() {   # pubmed / arxiv
  local ds=$1
  train "$ds" frozen --dec_mode frozen || return
  local res=$OUT/train_v2/${ds}_frozen w=$OUT/sweep/${ds}_pl_frozen
  mkdir -p "$w"
  # LED-init on the same validation documents (args/loader taken from the v2 run, which loads safely)
  decode_valid "$ds" led-init "$w" infer_led.py --ckpt "$res/ema_0.999_000000.pt" --decoding hyre
  local best; best=$(sweep_and_pick "$ds" frozen) || { report "- $ds: no checkpoint selected"; return; }
  report "\n## $ds (frozen)\nselected on validation: \`$best\`\n\n\`\`\`\n$(cat "$w/SWEEP.md")\n\`\`\`"
  decode_test "$ds" v2frozen infer_no_ddim.py --ckpt "$best"
  decode_test "$ds" led-init infer_led.py --ckpt "$res/ema_0.999_000000.pt" --decoding hyre
  compare "$ds test: HyRe-DDPM vs LED-init  [A = HyRe]" "$OUT/scores/v2frozen_$ds.per_doc.csv" "$OUT/scores/led-init_$ds.per_doc.csv"
}

track_efficiency() {
  local ds=booksum c=$OUT/train_v2/booksum_frozen/ema_0.999_000500.pt
  [[ -f $c ]] || return
  local primer; primer=$(python -c "import json,sys;print(json.load(open('$(dirname "$c")/training_args.json'))['pretrained_primer'])")
  step "efficiency_$ds" "${PROJ[$ds]}" python "$S/profile_efficiency.py" --ckpt "$c" --split test --batch_size 1 \
      --led_path "$primer" --lengths 2048 4096 8192 16384 --n_per_len 10 --n_ddim 0 --throughput_bs 8 \
      --out "$OUT/analysis/efficiency_v2_$ds"
  report "\n## Inference cost (BookSum test documents, one GPU)\n\`\`\`\n$(cat "$OUT/analysis/efficiency_v2_$ds/efficiency.json" 2>/dev/null)\n\`\`\`"
}

# --- extra tracks (for a second machine:  PIPE_TAG=b TRACKS="govreport_xattn_eval booksum_seed2 booksum_xattn")
track_xattn_eval() {   # evaluate a trained xattn run and its matched no-prefix control
  local ds=$1 best_x best_c
  for v in xattn xattn_noprefix; do
    [[ -f $OUT/train_v2/${ds}_$v/ema_0.999_001500.pt ]] || train "$ds" "$v" --dec_mode xattn $([[ $v == xattn_noprefix ]] && echo --prefix none) || return
  done
  best_x=$(sweep_and_pick "$ds" xattn) || { report "- $ds xattn: no checkpoint selected"; return; }
  best_c=$(sweep_and_pick "$ds" xattn_noprefix) || { report "- $ds xattn_noprefix: no checkpoint selected"; return; }
  report "\n## $ds xattn (decoder cross-attention trained) and its no-prefix control\nselected: \`$best_x\` / \`$best_c\`\n\n\`\`\`\n$(cat "$OUT/sweep/${ds}_pl_xattn/SWEEP.md")\n$(cat "$OUT/sweep/${ds}_pl_xattn_noprefix/SWEEP.md")\n\`\`\`"
  decode_test "$ds" v2xattn infer_no_ddim.py --ckpt "$best_x"
  decode_test "$ds" v2xattnnoprefix infer_no_ddim.py --ckpt "$best_c"
  compare "$ds test: xattn vs xattn without prefix (matched control)  [A = xattn]" \
    "$OUT/scores/v2xattn_$ds.per_doc.csv" "$OUT/scores/v2xattnnoprefix_$ds.per_doc.csv"
  compare "$ds test: xattn vs LED-init  [A = xattn]" "$OUT/scores/v2xattn_$ds.per_doc.csv" "$OUT/scores/led-init_$ds.per_doc.csv"
}

track_seed2() {   # second training seed of the main BookSum model (variance across seeds)
  local ds=$1
  train "$ds" frozen_seed2 --dec_mode frozen --seed 2 || return
  local best; best=$(sweep_and_pick "$ds" frozen_seed2) || { report "- $ds seed 2: no checkpoint selected"; return; }
  report "\n## $ds frozen, seed 2\nselected on validation: \`$best\`\n\n\`\`\`\n$(cat "$OUT/sweep/${ds}_pl_frozen_seed2/SWEEP.md")\n\`\`\`"
  decode_test "$ds" v2frozenseed2 infer_no_ddim.py --ckpt "$best"
  compare "$ds test: seed 2 vs LED-init  [A = seed 2]" "$OUT/scores/v2frozenseed2_$ds.per_doc.csv" "$OUT/scores/led-init_$ds.per_doc.csv"
  compare "$ds test: seed 2 vs seed 1  [A = seed 2, B = seed 1]" "$OUT/scores/v2frozenseed2_$ds.per_doc.csv" "$OUT/scores/v2frozen_$ds.per_doc.csv"
}

run_track() {
  case $1 in
    booksum_w4k) track_w4k booksum ;;
    govreport_w4k) track_w4k govreport ;;
    govreport_test) track_govreport_test ;;
    booksum_abl) track_booksum_abl ;;
    pubmed) track_frozen_dataset pubmed ;;
    arxiv) track_frozen_dataset arxiv ;;
    efficiency) track_efficiency ;;
    govreport_xattn_eval) track_xattn_eval govreport ;;
    booksum_xattn) track_xattn_eval booksum ;;
    booksum_seed2) track_seed2 booksum ;;
    *) log "unknown track $1" ;;
  esac
  log "track $1 finished"
}

# ------------------------------------------------------------------ schedule: round-robin over GPUs
exec 9>"$OUT/state/pipeline${PIPE_TAG:+_$PIPE_TAG}.lock"; flock -n 9 || { echo "10_pipeline.sh is already running"; exit 1; }
report "\n# Pipeline run started $(date '+%F %T') on $(hostname), GPUs: ${GPUS[*]}\n"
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
report "\n# Pipeline finished $(date '+%F %T')\n"
log "all tracks finished; report: $REPORT"
