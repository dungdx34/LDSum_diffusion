#!/usr/bin/env bash
# _job.sh NAME DIR CMD... — runs one job inside project DIR and records its state in $OUT/state/
name=$1; dir=$2; shift 2
mkdir -p "$OUT/state"
echo "$(hostname) $$ $(date '+%F %T') GPU=${CUDA_VISIBLE_DEVICES:-?} DIR=$dir" > "$OUT/state/$name.running"
rm -f "$OUT/state/$name.failed"
cd "$dir" || { echo "cannot cd to $dir"; echo "exit cd" > "$OUT/state/$name.failed"; rm -f "$OUT/state/$name.running"; exit 1; }
export HYRE_REPO="$dir" PYTHONPATH="$dir:${PYTHONPATH:-}"
"$@"; rc=$?
rm -f "$OUT/state/$name.running"
if [[ $rc -eq 0 ]]; then date '+%F %T' > "$OUT/state/$name.done"; else echo "exit $rc $(date '+%F %T')" > "$OUT/state/$name.failed"; fi
exit $rc
