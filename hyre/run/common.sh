# common.sh — GPU job queue with resume (sourced by the run scripts)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/config.sh"
# GPUs can be overridden without editing config.sh:  GPU_LIST="2 3" bash run/01_infer.sh
if [[ -n "${GPU_LIST:-}" ]]; then read -r -a GPUS <<< "$GPU_LIST"; fi
SLOTS_PER_GPU=${SLOTS_PER_GPU:-1}
export OUT
# CUDA kernel JIT cache (B200 + older torch: kernels are JIT-compiled from PTX on first use). A shared,
# large cache makes the compilation a one-time cost for every job and every pod that mounts the storage.
export CUDA_CACHE_MAXSIZE=${CUDA_CACHE_MAXSIZE:-4294967296}
export CUDA_CACHE_PATH=${CUDA_CACHE_PATH:-$OUT/.nv_cache}
mkdir -p "$CUDA_CACHE_PATH"
[[ -n "${ROUGE_HOME:-}" ]] && export PERL5LIB="$ROUGE_HOME:${PERL5LIB:-}"
S="$(cd "$HERE/.." && pwd)"          # the hyre_scripts folder (can live anywhere)
mkdir -p "$OUT/logs" "$OUT/outputs" "$OUT/scores" "$OUT/analysis" "$OUT/state"

# one slot per (GPU, k) with k < SLOTS_PER_GPU
SLOTS=()
for g in "${GPUS[@]}"; do for ((k = 0; k < SLOTS_PER_GPU; k++)); do SLOTS+=("$g"); done; done
declare -a SLOT_PID=()
declare -a ALL_JOBS=()

# state of a job: done | running | failed | todo
job_state() {
  local n=$1 st="$OUT/state"
  if [[ -f $st/$n.done ]]; then echo done; return; fi
  if [[ -f $st/$n.running ]]; then
    read -r host pid _ < "$st/$n.running"
    if [[ $host != "$(hostname)" ]] || kill -0 "$pid" 2>/dev/null; then echo running; return; fi
    rm -f "$st/$n.running"                      # stale lock from a killed run on this host
  fi
  if [[ -f $st/$n.failed ]]; then echo failed; return; fi
  echo todo
}

# launch NAME DIR CMD... : skips finished/running jobs, otherwise runs CMD inside DIR on the first free slot.
launch() {
  local name=$1 dir=$2; shift 2
  local s; s=$(job_state "$name")
  if [[ $s == done && -z "${FORCE:-}" ]]; then echo "skip  $name (done)"; return; fi
  if [[ $s == running ]]; then echo "skip  $name (running: $(cat "$OUT/state/$name.running"))"; return; fi
  while true; do
    for i in "${!SLOTS[@]}"; do
      local pid=${SLOT_PID[$i]:-}
      if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
        CUDA_VISIBLE_DEVICES=${SLOTS[$i]} MASTER_PORT=$((29500 + 10 * ${SLOTS[$i]} + i % 10)) \
          OPENAI_LOGDIR="$OUT/logs/$name" nohup bash "$HERE/_job.sh" "$name" "$dir" "$@" > "$OUT/logs/$name.log" 2>&1 &
        SLOT_PID[$i]=$!
        ALL_JOBS+=("$!:$name")
        echo "[$(date +%H:%M:%S)] start $name on GPU ${SLOTS[$i]} (pid $!)  log: $OUT/logs/$name.log"
        return
      fi
    done
    sleep 15
  done
}

wait_all() {
  local failed=0
  for j in "${ALL_JOBS[@]}"; do
    local pid=${j%%:*} name=${j#*:}
    if wait "$pid"; then echo "  OK    $name"; else
      echo "  FAIL  $name  (log: $OUT/logs/$name.log)"; failed=1
      grep -q -i "out of memory" "$OUT/logs/$name.log" && echo "        -> CUDA OOM: rerun the same script with a smaller BATCH=..."
    fi
  done
  ALL_JOBS=(); SLOT_PID=()
  return $failed
}

have() { [[ -n "${1:-}" && -f "$1" ]]; }

# --set overrides for a dataset (from DATA_SET in config.sh)
set_args() { local v=${DATA_SET[$1]:-}; [[ -n $v ]] && echo "--set $v"; }

# dataloader module of a dataset's project (exported before launching its job)
use_loader() { export HYRE_DATALOADER="${DATALOADER[$1]:-}"; }

bs_args() {
  local a=(--nltk_data "$NLTK")
  if [[ -n "${ROUGE_HOME:-}" && -f "$ROUGE_HOME/ROUGE-1.5.5.pl" ]]; then
    a+=(--rouge_home "$ROUGE_HOME")
  else
    echo "[warn] ROUGE_HOME not set or ROUGE-1.5.5.pl missing: using rouge-score (python)" >&2
  fi
  if [[ -d "$BS_MODEL" ]]; then
    a+=(--bs_model "$BS_MODEL" --bs_layers "$BS_LAYERS")
    [[ -n "$BS_BASELINE" ]] && a+=(--bs_baseline "$BS_BASELINE")
  else
    echo "[warn] BERTScore model $BS_MODEL not found: scoring ROUGE only" >&2
  fi
  echo "${a[@]}"
}
