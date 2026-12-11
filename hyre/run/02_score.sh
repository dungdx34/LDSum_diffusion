#!/usr/bin/env bash
# 02 — one scoring protocol for every system we ran. BERTScore uses a little GPU memory.
#   bash run/02_score.sh old    # existing outputs (LED, BART, LLMs, ...) — can run while 01 runs
#   bash run/02_score.sh new    # new HyRe / ablation outputs, after 01
source "$(dirname "$0")/common.sh"
WHAT=${1:-all}
read -r -a BS <<< "$(bs_args)"
if [[ $WHAT == old || $WHAT == all ]]; then
  for NAME in "${!OLD[@]}"; do
    have "${OLD[$NAME]}" || continue
    launch "score_$NAME" "$S" python "$S/rescore.py" --inputs "${OLD[$NAME]}" --name "$NAME" \
      --out "$OUT/scores/$NAME" "${BS[@]}"
  done
fi
if [[ $WHAT == new || $WHAT == all ]]; then
  for F in "$OUT"/outputs/*/outputs.jsonl; do
    D=$(dirname "$F"); NAME=$(basename "$D")
    [[ $NAME == smoke_* || $NAME == alpha_val_* ]] && continue
    [[ -f $D/config.json ]] || { echo "skip $NAME: inference not finished (no config.json)"; continue; }
    DSN=${NAME##*_}                                  # dataset = last part of the name
    RR=()
    if have "${RAW_TEST[$DSN]:-}"; then
      REFS=$OUT/refs/${DSN}_test.jsonl; mkdir -p "$OUT/refs"
      [[ -f $REFS ]] || python "$S/export_refs.py" --input "${RAW_TEST[$DSN]}" --out "$REFS"
      RR=(--raw_refs "$REFS")
    fi
    launch "score_$NAME" "$S" python "$S/rescore.py" --inputs "$F" --name "$NAME" --out "$OUT/scores/$NAME" "${RR[@]}" "${BS[@]}"
  done
fi
wait_all
