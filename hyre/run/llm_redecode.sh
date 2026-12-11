#!/usr/bin/env bash
# llm_redecode.sh NAME DS — forget the DECODING results of one LLM track (validation sweep, test, scores) so that
# 14_pipeline_llm.sh decodes again with the current llm_infer.py; the fine-tuned checkpoints are kept (no retraining).
# Do not run it while that track is running.
#   bash run/llm_redecode.sh qwen3-1.7b booksum
source "$(dirname "$0")/common.sh"
m=${1:?name}; ds=${2:?dataset}
if pgrep -f "llm_infer.py --model .*/llm/${m}_${ds}/" > /dev/null; then echo "a decoding of ${m}_${ds} is running: stop it first"; exit 1; fi
[[ -f $OUT/llm/${m}_${ds}/DONE ]] || echo "warning: $OUT/llm/${m}_${ds} has no DONE (training not finished)"
old=$OUT/llm_old_decoding/${m}_${ds}_$(date +%Y%m%d_%H%M%S); mkdir -p "$old"
for d in "$OUT/sweep/llm_${m}_${ds}" "$OUT/outputs/${m}_${ds}"; do [[ -e $d ]] && mv "$d" "$old/"; done
for f in "$OUT/scores/${m}_${ds}".*; do [[ -e $f ]] && mv "$f" "$old/"; done
rm -f "$OUT"/state/pl_llmval_${m}_${ds}_*.{done,failed,running} "$OUT"/state/pl_llmvalscore_${m}_${ds}_*.{done,failed,running} \
      "$OUT"/state/pl_test_${m}_${ds}.{done,failed,running} "$OUT"/state/pl_score_${m}_${ds}.{done,failed,running}
echo "old decoding moved to $old; ${m}_${ds} will be decoded again by 14_pipeline_llm.sh"
