#!/usr/bin/env bash
# wait_then.sh — start a command only when a condition is met (checked every 5 minutes).
#
#   bash run/wait_then.sh --log FILE --pattern "track pubmed_frozen finished" -- CMD ARGS...
#   bash run/wait_then.sh --gone "12_pipeline_rp.sh" -- CMD ARGS...        (no such process left)
#   bash run/wait_then.sh --state NAME [--state NAME2] -- CMD ARGS...       ($OUT/state/NAME.done exists)
# Several conditions = all of them. Use with nohup ... & so it survives the terminal.
set -uo pipefail
LOGS=(); PATS=(); GONE=(); STATES=(); EVERY=300
while [[ $# -gt 0 ]]; do
  case $1 in
    --log) LOGS+=("$2"); shift 2 ;;
    --pattern) PATS+=("$2"); shift 2 ;;
    --gone) GONE+=("$2"); shift 2 ;;
    --state) STATES+=("$2"); shift 2 ;;
    --every) EVERY=$2; shift 2 ;;
    --) shift; break ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
[[ $# -gt 0 ]] || { echo "no command after --"; exit 2; }
[[ ${#LOGS[@]} -eq ${#PATS[@]} ]] || { echo "--log and --pattern must come in pairs"; exit 2; }
OUTD=${OUT:?set OUT to the runs folder (see run/config.sh)}
ready() {
  local i
  for i in "${!LOGS[@]}"; do grep -qF -- "${PATS[$i]}" "${LOGS[$i]}" 2>/dev/null || return 1; done
  local pid
  for p in "${GONE[@]}"; do                     # a matching process other than wait_then.sh itself
    for pid in $(pgrep -f -- "$p"); do
      tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "wait_then.sh" || return 1
    done
  done
  for s in "${STATES[@]}"; do [[ -f $OUTD/state/$s.done ]] || return 1; done
  return 0
}
echo "[$(date '+%F %T')] waiting for: logs=${PATS[*]:-} gone=${GONE[*]:-} states=${STATES[*]:-}"
until ready; do sleep "$EVERY"; done
echo "[$(date '+%F %T')] condition met, running: $*"
exec "$@"
