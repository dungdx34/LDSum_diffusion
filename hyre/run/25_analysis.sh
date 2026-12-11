#!/usr/bin/env bash
# 25_analysis.sh — analyses added to the paper, all from EXISTING models/outputs (no training):
#   (1) retrieval analysis of the main model on arXiv and BookSum (1 GPU, encoding only)
#   (2) dataset statistics (CPU, tokenizer only)
#   (3) validation curves of the checkpoint selection, HyRe vs LED-ft over the seeds (CPU, reads sweep files)
#   CUDA_VISIBLE_DEVICES=0 nohup bash run/25_analysis.sh > $OUT/analysis.out 2>&1 &
#   results: $OUT/analysis/{retrieval_arxiv,retrieval_booksum}/RETRIEVAL.md, DATASET_STATS.md, val_curves/
source "$(dirname "$0")/common.sh"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
A=$OUT/analysis; mkdir -p "$A"
WHAT=${WHAT:-"retrieval stats curves"}

ckpt_of() {   # ckpt_of RUN DS -> checkpoint used for the test outputs
  python -c "import json,sys;c=json.load(open(sys.argv[1]));print((c.get('inference') or {}).get('ckpt',''))" "$OUT/outputs/$1_$2/config.json"
}

if [[ $WHAT == *retrieval* ]]; then
  for pair in "arxiv:v2frozencleanrp" "booksum:v2frozenrp"; do
    ds=${pair%%:*}; run=${pair#*:}; ck=$(ckpt_of "$run" "$ds")
    [[ -f $ck ]] || { echo "retrieval $ds: checkpoint of $run not found ($ck)"; continue; }
    fc=$OUT/scores/fact_${run}_$ds.per_doc.csv; [[ -f $fc ]] || fc=""
    echo "[$(date '+%F %T')] retrieval $ds ($run, $ck)"
    ( cd "${PROJ[$ds]}" && PYTHONPATH="${PROJ[$ds]}:${PYTHONPATH:-}" python "$S/retrieval_analysis.py" --ckpt "$ck" --split test \
        --raw "${RAW_TEST[$ds]}" --out "$A/retrieval_$ds" --batch_size "${RBATCH:-2}" ${fc:+--fact_csv "$fc"} ) > "$A/retrieval_$ds.log" 2>&1 \
      || echo "retrieval $ds FAILED (see $A/retrieval_$ds.log)"
  done
fi

if [[ $WHAT == *stats* ]]; then
  files=()
  for ds in arxiv pubmed govreport booksum; do
    t=${RAW_TEST[$ds]}; v=${RAW_VALID[$ds]}; tr="$(dirname "$t")/train.${t##*.}"
    for sp in "train=$tr" "valid=$v" "test=$t"; do [[ -f ${sp#*=} ]] && files+=("$ds:$sp"); done
  done
  tokdir=${TOKDIR:-$(python -c "import json,sys;print(json.load(open(sys.argv[1])).get('pretrained_primer',''))" "$(dirname "${CKPT[booksum]}")/training_args.json")}
  [[ -d $tokdir ]] || tokdir=${tokdir/\/nlp\/dungdx4\//\/nlp\/users\/dungdx4\/}     # storage moved: old absolute path
  echo "[$(date '+%F %T')] dataset statistics (tokenizer $tokdir)"
  python "$S/dataset_stats.py" --tokenizer "$tokdir" --files "${files[@]}" --out "$A/DATASET_STATS.md" > "$A/dataset_stats.log" 2>&1 \
    || echo "dataset statistics FAILED (see $A/dataset_stats.log)"
fi

if [[ $WHAT == *curves* ]]; then
  echo "[$(date '+%F %T')] validation curves; sweep folders found:"; ls "$OUT/sweep" | grep -E "^(booksum|arxiv)_pl_(frozen|ledft)" | grep -v -E "read|_k[0-9]|_c[0-9]|_lp[0-9]|gated|static|nodiff|w4k"
  python "$S/val_curves.py" --sweep "$OUT/sweep" --out "$A/val_curves" \
    --panel "BookSum|booksum|HyRe=frozen_rp,frozen_seed2_rp,frozen_seed3_rp|LED-ft=ledft_lr1e-5_rp,ledft_lr1e-5_seed2_rp,ledft_lr1e-5_seed3_rp" \
    --panel "arXiv|arxiv|HyRe=frozenclean_rp,frozenclean_seed2_rp,frozenclean_seed3_rp|LED-ft=ledftclean_lr1e-5_rp,ledftclean_lr1e-5_seed2_rp,ledftclean_lr1e-5_seed3_rp" \
    > "$A/val_curves.log" 2>&1 || echo "curves FAILED (see $A/val_curves.log)"
  cat "$A/val_curves/VAL_CURVES.md" 2>/dev/null
fi
echo "[$(date '+%F %T')] done; results in $A"
for f in "$A"/retrieval_*/RETRIEVAL.md "$A/DATASET_STATS.md"; do [[ -f $f ]] && { echo; echo "=== $f"; cat "$f"; }; done
