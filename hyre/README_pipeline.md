# HyRe-DDPM revision — experiment scripts

## Quick start: run everything with the scripts in `run/`

1. Edit **only** `run/config.sh`: one project folder per dataset (`PROJ`), the checkpoint of each dataset
   (`CKPT`), dataset-path overrides if needed (`DATA_SET`), existing output files (`OLD`), LED model, NLTK,
   BERTScore model. The `hyre_scripts/` folder can live anywhere; every job is run inside the project
   of its dataset, so each checkpoint is loaded with the code that trained it.
2. Smoke-test each project once: `DS=pubmed bash hyre_scripts/run/00_smoke_test.sh` (then arxiv, govreport, booksum).
3. Run the rest: `bash hyre_scripts/run/run_all.sh` (or phase by phase, see below).

`run_all.sh` executes the phases in dependency order; inside each phase the jobs run in parallel,
one job per GPU listed in `GPUS` (a simple queue: a new job starts when a GPU becomes free).

| Script | What it runs | Depends on |
|---|---|---|
| `00_smoke_test.sh` | 16 docs + allclose check; prints backbone / params / x0-eps / L_p; **stops the pipeline if z_plan depends on DDIM** | — |
| `01_infer.sh` | inference without DDIM on 4 test sets, the arXiv ablation checkpoints, leakage diagnostic | 00 |
| `02_score.sh old` | re-scores existing outputs (LED, BART, LLMs, Nemotron, old alpha=0.1 run) | — (runs in parallel with 01) |
| `02_score.sh new` | scores the new HyRe and ablation outputs | 01 |
| `03_analysis.sh` | bootstrap, length buckets, example selection, `RESULTS_SUMMARY.md` | 02 |
| `04_efficiency.sh` | latency / memory / throughput (**alone on an idle GPU**) | — (last in run_all) |
| `05_alpha_sweep.sh` | optional: alpha sweep on a validation subset | — |
| `06_train_variants.sh` | optional: NARP training variants (needs the patch) | — (start early: longest) |
| `07_ckpt_sweep.sh` | checkpoint sweep on ~200 validation docs: every EMA checkpoint with/without prefix vs the init LED (`DS=govreport bash run/07_ckpt_sweep.sh`) | ~10 min per run |

Phases can also be started by hand, e.g. `bash run/06_train_variants.sh` right after the smoke test,
and `bash run/02_score.sh old` while `01_infer.sh` is running. Logs: `revision_runs/logs/<job>.log`.
When finished, send `revision_runs/RESULTS_SUMMARY.md` (everything is collected there).

Notes for running several jobs on one node: each job gets its own `CUDA_VISIBLE_DEVICES`,
`MASTER_PORT` and `OPENAI_LOGDIR`. If `dist_util.setup_dist()` ignores `MASTER_PORT` and uses a fixed
port, run one job per pod (Run:ai) or set `GPUS=(0)`.

### Starting with 1 GPU and adding GPUs later (resume)

Every job records its state in `revision_runs/state/` (`.running`, `.done`, `.failed`). Re-running any
script **skips** jobs that are done or still running and starts only the remaining ones, so:

```bash
bash run/status.sh                          # what is done / running / failed / todo
GPU_LIST="0" bash run/00_smoke_test.sh      # now, on the one GPU you have
GPU_LIST="0" bash run/01_infer.sh           # starts the inference jobs one after another
# ... later, a second GPU becomes free: open another terminal and run the SAME script on it
GPU_LIST="1" bash run/01_infer.sh           # picks up only the jobs nobody has started
GPU_LIST="1" bash run/02_score.sh old       # or score existing outputs there
```
A failed job (e.g. CUDA OOM) is restarted by re-running its script, e.g. `BATCH=4 GPU_LIST="1" bash run/01_infer.sh`.
`FORCE=1` reruns finished jobs. If a pod is killed, its `.running` file stays: on the same host the
stale lock is detected automatically; from another pod delete `revision_runs/state/<job>.running` by hand.

### GPU memory

PyTorch only allocates what a job needs; it does not take all VRAM. The main term during beam search is
the decoder's cross-attention cache over the 16K-token input, roughly
`batch x beams x input_len x d_model x 2 x decoder_layers x 4 bytes`:
* LED-base (d=768, 6 decoder layers), batch 8, 4 beams, 16K tokens: about 19 GB, plus encoder activations;
* LED-large (d=1024, 12 decoder layers), same setting: about 52 GB.
These are estimates; check with `nvidia-smi` during the smoke test. If a job uses less than half of the
GPU, either raise `BATCH` or let two jobs share the GPU with `SLOTS_PER_GPU=2`. Scoring jobs (BERTScore)
need a few GB and can always share. **Never share the GPU with `04_efficiency.sh`**: the script refuses to
start if the GPU is busy.

### ROUGE backend

With `ROUGE_HOME` set in `config.sh`, `rescore.py` uses the official Perl ROUGE-1.5.5 (`-a -m -n 2`) with
the text preparation of the authors' scripts, twice: one line per summary (gives R-1, R-2 and
sentence-level ROUGE-L, as the old `pyrouge_score_all_multi` script) and one sentence per line (gives
summary-level ROUGE-L, as `evaluate_rouge.py`). Per-document scores come from `-d`, for the bootstrap.
pyrouge and the Perl module XML::Parser are NOT needed: the files are written in ROUGE's sentence-per-line
format (`-z SPL`) and a copy of `ROUGE-1.5.5.pl` without `use XML::DOM` is run (identical scores to pyrouge,
checked per document). Only Perl's `DB_File` is needed (part of the standard Ubuntu perl).
BERTScore: without the `bert_score` package, `rescore.py` uses `bertscore_local.py` (torch + transformers only),
a re-implementation of bert_score 0.3.13 that gives identical P/R/F (checked per document).
Without `ROUGE_HOME` it falls back to Google `rouge-score`, whose numbers differ slightly.

### Dataset formats and references

Each project's own dataloader is used, so the two formats (PubMed/arXiv `article_text`/`abstract_text`,
Gov-Report/BookSum `source`/`target`) need no change in the scripts. The dataloader truncates references
to `max_output_len` tokens; `infer_no_ddim.py` reports `share_refs_hitting_label_cap` in `config.json`.
`02_score.sh new` therefore scores HyRe outputs against the raw test references (`RAW_TEST` in
`config.sh`, exported by `export_refs.py`, tags `<S>`, `</S>`, `<sent-sep>` removed). The match is by
position in the split and is checked: if the first words of the decoded and raw references agree for
fewer than 90% of documents, scoring stops instead of using misaligned references.

The sections below document each step individually.


Copy the folder `hyre_scripts/` into the LDSum repo root (next to `inference_main_mem.py`) and run
everything from the repo root. All model loading, decoding settings and reference decoding mirror
`inference_main_mem.py`, so numbers stay comparable with the paper. Offline server: every model path
(BERTScore model, NLTK data, LED baseline) is a local path.

Each step says which `\TODO` in `access.tex` it fills.

## Step 0 — read the config (minutes, fills Implementation Details / Table hyperparams)

`infer_no_ddim.py` writes `config.json` with: `pretrained_primer`, hidden size, layer counts,
total / non-backbone parameter counts, `diffusion_steps`, `noise_schedule`, `predict_xstart`,
`schedule_sampler`, `sequence_len`, the real prefix length (`zplan_shape_last_batch`), etc.
Use it to settle **LED-base vs LED-large**, the parameter count (477M?), $\mathbf{x}_0$ vs ε, $L_p$, and
whether CFG dropout was used in training (if not, delete the CFG clause in Section IV-C).

## Step 1 — inference without DDIM on the full test sets (GPU, hours)

```bash
for DS in pubmed arxiv govreport booksum; do
  python hyre_scripts/infer_no_ddim.py --ckpt $CKPT_DIR/$DS/ema_0.9999_XXXXXX.pt --split test \
      --batch_size 8 --out outputs/${DS}_alpha0 --check_allclose 3
done
```
* `--check_allclose 3` runs the old DDIM path on 3 batches and logs `max|dz|` and identical outputs
  → fills the TODO in Section IV-A ("we verified that z_plan depends only on the source").
  If `max|dz|` is not ~0, **stop** and tell me: z_plan then depends on the DDIM loop.
* `config.json` → `n_docs` / `n_unique` (full split, no duplicates), `share_truncated_src`
  (dataset table), `share_refs_hitting_label_cap` (if > 5 %, references were truncated: rescore with
  `--raw_refs`).
* For PubMed / Gov-Report / BookSum the new numbers must equal the paper's (same checkpoint, α=0).
  arXiv gives the new main row (expected 36.08 R-1).
* Re-run the **ablation checkpoints** (No Memory, $L_p$=256, chunk 1024, w/o diffusion) the same way on
  arXiv so every ablation table uses α = 0.

## Step 2 — one scoring protocol for everything (CPU + 1 GPU for BERTScore)

```bash
python hyre_scripts/rescore.py --inputs outputs/pubmed_alpha0/outputs.jsonl --name HyRe-PubMed \
    --out scores/hyre_pubmed --nltk_data $NLTK --bs_model $BS_MODEL --bs_layers 8
# same command for: LED-large, BART, every zero-shot LLM, Nemotron (their saved outputs),
# the ablation runs, and alpha_sweep outputs
```
Prints a LaTeX row `R-1 & R-2 & R-Lsum (R-L) & BS`. Fills every cell of Tables 1–2 for systems run
by us (including rougeL for LLM/Nemotron rows and rougeLsum for BART), the R-L/BS of arXiv,
and the "versions" TODOs (rouge-score / BERTScore versions and model are in the JSON).
BERTScore must be recomputed for **all** our rows with the same model; literature rows stay as reported.

## Step 3 — significance (CPU, minutes) → Section VI-C

```bash
python hyre_scripts/bootstrap.py --a scores/hyre_pubmed.per_doc.csv --b scores/led_pubmed.per_doc.csv \
    --name_a HyRe-DDPM --name_b LED-large --out scores/boot_pubmed_led.json
```
Pairs to run: HyRe vs LED (4 datasets), full vs w/o diffusion (arXiv), Hopfield vs No Memory (arXiv),
α=0.1 vs α=0 (arXiv; use the old α=0.1 outputs).

## Step 4 — results by input length (CPU) → Table tab:length

```bash
python hyre_scripts/length_buckets.py --base scores/hyre_govreport.per_doc.csv \
    --others LED-large=scores/led_govreport.per_doc.csv --metric rouge1
```

## Step 5 — qualitative examples (CPU) → Table tab:qualitative_led

```bash
python hyre_scripts/select_examples.py --hyre outputs/arxiv_alpha0/outputs.jsonl \
    --led <LED arXiv outputs> --k 2 --out examples_arxiv.tex
```
Picks the 2 largest gains and 2 largest losses vs LED by a fixed rule; read them and write one sentence
per failure type.

## Step 6 — inference cost (GPU, ~1 hour) → Table tab:efficiency

```bash
python hyre_scripts/profile_efficiency.py --ckpt $CKPT_DIR/govreport/ema.pt --split test \
    --led_path $LED_GOVREPORT --lengths 2048 4096 8192 16384 --n_per_len 20 --n_ddim 5 \
    --throughput_bs 8 --out outputs/efficiency_govreport
```
Reports latency (mean/median s/doc), activation memory above the resident weights plus weight size,
throughput, and mean generated tokens (decoding time depends on output length; mention it if HyRe and
LED differ). `--n_ddim 5` keeps the slow α=0.1 path to 5 docs per length.

## Step 7 — leakage diagnostic (GPU, < 1 hour) → Table tab:leak

```bash
python hyre_scripts/leak_check.py --ckpt $CKPT_DIR/arxiv/ema.pt --split valid --max_docs 400 \
    --batch_size 8 --out outputs/leak_arxiv.json
```

## Step 8 (optional) — α sensitivity on a validation subset → Table tab:ablation_alpha

```bash
python hyre_scripts/alpha_sweep.py --ckpt ... --split valid --stride 13 --max_docs 500 --batch_size 16 \
    --out outputs/arxiv_alpha_val --stage cache        # DDIM once per doc (slow part)
python hyre_scripts/alpha_sweep.py --ckpt ... --split valid --out outputs/arxiv_alpha_val --stage decode
```
Only needed if you want the α table on validation instead of test. Since α = 0 is fixed a priori in
the revision, the existing test-set table can stay as an analysis.

## Step 9 (optional, training) — NARP variants → Section VI-A.5 and contribution 2

See `narp_training_variants.py`. Priority: `NARP_MODE=zplan` on PubMed (same steps/batch/lr),
then `NARP_MODE=zplan AUX_ONLY=1`. Evaluate with Step 1 + 2 + 3.

## Same-budget LED (optional)

In the LED fine-tuning script add `max_steps=<HyRe steps>` (and the same effective batch size) to
`Seq2SeqTrainingArguments`, then score with Steps 1–3. If you do not run it, state the LED training
budget in Implementation Details (the paper has a TODO for it).

## Order and cost

| Step | Hardware | Time (estimate) | Needed for |
|---|---|---|---|
| 0–1 | 1 GPU | a few hours per dataset (no DDIM) | everything |
| 2–5 | CPU (+GPU for BERTScore) | 1 day | tables, significance, length, examples |
| 6–7 | 1 GPU | 1–2 hours | efficiency, leakage |
| 8 | 1 GPU | ~1 day for 500 docs | optional |
| 9 | training run(s) | 1 run each | optional but strongest answer to R4 |


## v2: fine-tuning that fixes the training problems (`v2/`, `run/08_train_v2.sh`)

`v2/hyre_v2.py` lists the 10 problems found in the submitted training code and how v2 fixes each one
(decoder used as denoiser, detached prefix, NARP target leak, single repeated z_plan vector, untrained
Hopfield scorer, lr-schedule bug, EMA 0.9999 over only 2.5K updates, decoder-input convention, missing global
attention, slow encoder). Training reuses the project's own dataloader, model factory and the
`training_args.json` of the submitted run, so only those changes differ.

    DS=govreport bash run/08_train_v2.sh                                   # variant "frozen" (default)
    DS=govreport RESDIR=$OUT/train_v2/govreport_frozen TAG=v2_frozen bash run/07_ckpt_sweep.sh

`<out>/log.jsonl` logs `val_gain` = validation AR loss without prefix minus with prefix (teacher forcing):
if it stays ~0 after a few hundred steps, the prefix is not helping and the run can be stopped early.
v2 checkpoints hold only the trained tensors; `hyre_common.load_model` rebuilds the rest from the LED
initialisation, so all inference / scoring scripts work unchanged.

## Round-3 experiments (13_pipeline_r3.sh) — requests of the 2nd-round reviewers
| track | reviewer request | new code |
|---|---|---|
| `<ds>_ledft` | R4: LED trained under identical budget | `--prefix none --dec_mode full` (main_v2), `v2/best_of.py` (pick lr on validation) |
| `<ds>_static` | R4 (b): learned prefix of equal capacity | `--prefix static` (hyre_v2.PlanResampler.forward_static) |
| `<ds>_long` | R4/R5: inputs > 20K tokens | `long_util.py` (windowed encoding), `infer_long.py` |
| `<ds>_eff` | R4/R5: latency, peak memory, breakdown | `profile_v2.py` |
Engine shared in `run/pipe_lib.sh` (copy of 12's; 12 is untouched). Report: `$OUT/PIPELINE_REPORT_R3.md`.

## Fine-tuned LLM baselines + faithfulness (14_pipeline_llm.sh)
* `llm/llm_data.py` — the protocol (instruction per dataset, Qwen3 chat template with thinking off, document cut to
  its first 16,384 LLM tokens, template never cut); written verbatim into every config.json
* `llm/llm_sft.py` — full fine-tuning, plain PyTorch (no accelerate/Trainer), loss on summary tokens only, logits only
  at summary positions, 4 evenly spaced checkpoints, resumable
* `llm/llm_infer.py` — decoding presets `hyre` (= LED/HyRe settings) and `plain`; chosen on validation
* `factuality.py` — AlignScore (nli_sp; official package if installed, else re-implementation on the official ckpt)
  and SummaC-ZS (NLI model, ~400-word source blocks); per-doc CSV for bootstrap.py --metrics alignscore summac_zs
Model names in LLM_MODELS must not contain "_".

## Gated memory prefix (17_pipeline_gated.sh)
`--prefix gated`: the prefix is not concatenated to the source states; every decoder layer gets an extra
cross-attention over the prefix, added as tanh(alpha_l) * attn(LN(h), prefix) with alpha_l = 0 at start
(starts as exactly the LED; tested: identical generations at init, original decoder weights never change,
gradients reach the plan only with NON-reentrant checkpointing, which main_v2.py enables for this mode).
