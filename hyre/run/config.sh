# =====================================================================
# config.sh — the ONLY file you need to edit. All run scripts source it.
# Paths can also be given as environment variables (e.g.  DATA_ROOT=/data bash run/22_pipeline_seeds.sh).
# =====================================================================
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}   # this repository (model code + hyre/)
OUT=${OUT:-$REPO/runs}                                   # all outputs, scores, logs, state
DATA_ROOT=${DATA_ROOT:-/path/to/datasets}                # arxiv-dataset/, pubmed-dataset/, govreport/, booksum/
MODELS=${MODELS:-/path/to/models}                        # local copies of the LED initialisations etc.
GPUS=(0)                                                 # GPUs this run may use (override: GPU_LIST="0 1")
BATCH=${BATCH:-8}                                        # inference batch size
SPLIT_TEST=test
SPLIT_VALID=valid
# Paths stored inside configs/<dataset>/training_args.json that must be rewritten for your machine:
# "old=new;old2=new2" (see configs/README.md)
export HYRE_PATH_REMAP=${HYRE_PATH_REMAP:-"/path/to/datasets=$DATA_ROOT;/path/to/models=$MODELS"}

# Dataloader module (file name without .py); dataloading_mem_infer reads both dataset formats.
declare -A DATALOADER=([pubmed]="" [arxiv]="" [govreport]="" [booksum]="")

# One code folder per dataset. With this repository, all datasets use the repository itself.
declare -A PROJ=([booksum]=$REPO [govreport]=$REPO [pubmed]=$REPO [arxiv]=$REPO)

# The v2 pipelines read the base arguments (data paths, LED initialisation, lengths) from
# $(dirname CKPT[ds])/training_args.json, i.e. from configs/<ds>/. The checkpoint file itself is only
# needed by the scripts that re-evaluate the PREVIOUS (HyRe-DDPM) model (01-07).
declare -A CKPT=(
  [booksum]=$REPO/hyre/configs/booksum/previous_model.pt
  [govreport]=$REPO/hyre/configs/govreport/previous_model.pt
  [pubmed]=$REPO/hyre/configs/pubmed/previous_model.pt
  [arxiv]=$REPO/hyre/configs/arxiv/previous_model.pt
)

# Optional KEY=VALUE overrides of training_args.json fields per dataset (e.g. "data_path=$DATA_ROOT/").
declare -A DATA_SET=([pubmed]="" [arxiv]="" [govreport]="" [booksum]="")

# Raw files (one json per line, in dataset order): scoring uses the FULL references from these files.
declare -A RAW_TEST=(
  [pubmed]="$DATA_ROOT/pubmed-dataset/test.txt"
  [arxiv]="$DATA_ROOT/arxiv-dataset/test.txt"
  [govreport]="$DATA_ROOT/govreport/test.jsonl"
  [booksum]="$DATA_ROOT/booksum/test.jsonl"
)
declare -A RAW_VALID=(
  [pubmed]="$DATA_ROOT/pubmed-dataset/val.txt"
  [arxiv]="$DATA_ROOT/arxiv-dataset/val.txt"
  [govreport]="$DATA_ROOT/govreport/validation.jsonl"
  [booksum]="$DATA_ROOT/booksum/validation.jsonl"
)

# --- offline resources for scoring
# Official Perl ROUGE-1.5.5 (as used for the paper). Must contain ROUGE-1.5.5.pl and data/WordNet-2.0.exc.db.
# Needs only Perl DB_File (no pyrouge, no XML::Parser: rouge_perl.py runs it with -z SPL). If "Cannot open exception db file" appears, rebuild the db:
#   cd $ROUGE_HOME/data && rm WordNet-2.0.exc.db && \
#   perl WordNet-2.0-Exceptions/buildExeptionDB.pl ./WordNet-2.0-Exceptions ./smart_common_words.txt ./WordNet-2.0.exc.db
# Empty = fall back to Google rouge-score (numbers differ slightly from the paper's).
ROUGE_HOME=${ROUGE_HOME:-/path/to/ROUGE-1.5.5}
NLTK=${NLTK:-$MODELS/nltk_data}          # must contain tokenizers/punkt_tab
BS_MODEL=${BS_MODEL:-$MODELS/bert-base-uncased}   # same model for ALL systems
BS_LAYERS=8                                # layer used for the numbers in the paper
BS_BASELINE=""                             # optional rescale tsv; empty = no rescaling

# --- arXiv ablation checkpoints (re-decoded with alpha=0); leave empty to skip.
# They are run inside ABL_PROJ (default: the arXiv project).
ABL_PROJ=${PROJ[arxiv]}
declare -A ABL=(
  [nomem]=""
  [lp256]=""
  [chunk1024]=""
  [nodiff]=""
)

# --- outputs that ALREADY exist, to be re-scored with the same protocol.
# Key format MUST be <system>_<dataset>, dataset in {pubmed, arxiv, govreport, booksum}.
# led_* and bart_* are the comparison systems in the analysis step. Missing files are skipped.
declare -A OLD=(
  [led_pubmed]=""
  [led_arxiv]=""
  [led_govreport]=""
  [led_booksum]=""
  [bart_pubmed]=""
  [bart_arxiv]=""
  [bart_govreport]=""
  [bart_booksum]=""
  [llama3-3b_pubmed]=""
  [llama3-8b_pubmed]=""
  [qwen3-0.6b_pubmed]=""
  [qwen3-4b_pubmed]=""
  [qwen3-8b_pubmed]=""
  [nemotron-3b_pubmed]=""
  [nemotron-8b_pubmed]=""
  # ... same 7 LLM/Nemotron keys for _arxiv, _govreport, _booksum
  [hyre-alpha0.1_arxiv]=""                 # old arXiv run with alpha=0.1 (37.30), for the alpha bootstrap
)

# --- inference cost (04_efficiency.sh)
EFF_DATASET=govreport                      # long documents, so the 16K bucket is filled
LED_MODEL_EFF=""                           # HF folder of the fine-tuned LED-large baseline for that dataset
EFF_GPU=0

# --- optional alpha sweep (05_alpha_sweep.sh)
ALPHA_DATASET=arxiv
ALPHA_STRIDE=13
ALPHA_MAXDOCS=500

# --- optional training variants (06_train_variants.sh), run inside the PubMed project.
# Apply the narp_training_variants.py patch to that project's gaussian_diffusion_mem.py first.
# {OUT} is replaced by a per-variant output folder. Use the same command/steps/batch/lr as the main model.
TRAIN_DATASET=pubmed
TRAIN_CMD='python main.py --checkpoint_path {OUT}'
TRAIN_VARIANTS=("zplan:NARP_MODE=zplan" "zplan_auxonly:NARP_MODE=zplan AUX_ONLY=1")
