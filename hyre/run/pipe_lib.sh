# pipe_lib.sh — the step engine of 12_pipeline_rp.sh (state files, waiting, OOM halving, retries, bootstrap
# compare), shared by newer pipelines. Copied, not moved: 12_pipeline_rp.sh keeps its own copy (a running bash
# script must not be edited). Source AFTER common.sh; set REPORT before sourcing to change the report file.
TRAIN_MICRO=${TRAIN_MICRO:-8}; TRAIN_ACCUM=${TRAIN_ACCUM:-3}; TRAIN_STEPS=${TRAIN_STEPS:-1500}
IBATCH=${IBATCH:-8}
SWEEP_CKPTS=${SWEEP_CKPTS:-"000500 001000 001500"}
REPORT=${REPORT:-$OUT/PIPELINE_REPORT.md}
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


# ------------------------------------------------------------------ tracks (repack fix)
identity() {   # identity DS A_RUN B_RUN -> share of identical summaries, mean lengths
  local ds=$1 a=$OUT/outputs/${2}_$1/outputs.jsonl b=$OUT/outputs/${3}_$1/outputs.jsonl
  [[ -f $a && -f $b ]] || return
  report "\n### $ds: identical outputs, $2 vs $3\n\`\`\`\n$(python - "$a" "$b" <<'PY'
import json, sys
A = {r["idx"]: r["gen"].strip() for r in map(json.loads, open(sys.argv[1]))}
B = {r["idx"]: r["gen"].strip() for r in map(json.loads, open(sys.argv[2]))}
k = [i for i in A if i in B]
w = lambda d: sum(len(d[i].split()) for i in k) / max(len(k), 1)
print(f"{sum(A[i] == B[i] for i in k)}/{len(k)} identical; mean words {w(A):.1f} vs {w(B):.1f}")
PY
)\n\`\`\`"
}

