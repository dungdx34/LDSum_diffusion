# Do Auxiliary Diffusion Objectives Help Memory Planning for Long-Document Summarization?

Code for the IEEE Access paper *"Do Auxiliary Diffusion Objectives Help Memory Planning for Long-Document
Summarization? A Controlled Study"* (Doan, Tran, Nguyen, Phan).

**HyRe** (Hybrid Retrieval) adds a 38.9M-parameter plan module to a frozen, fine-tuned LED-large-16384:
the encoded document is pooled into a chunk memory, a trainable top-k (Hopfield-style) read selects chunks,
and 32 learned queries attend to the memory and to the tokens of the selected chunks. The resulting
source-only prefix is read by the frozen decoder, either concatenated to the encoder states (main model) or
through gated cross-attention (variant). The plan is trained with the summarization loss, a regression onto
the summary embeddings and an auxiliary noise-prediction (diffusion) loss. **No diffusion is run at inference.**

## Repository layout

| path | content |
|---|---|
| `hyre/v2/` | **the revised model**: `hyre_v2.py` (plan module, retrieval, gated cross-attention, losses), `main_v2.py` (training), `trainer_v2.py` |
| `hyre/*.py` | inference (`infer_no_ddim.py`, `infer_long.py` for >16K tokens), scoring (`rescore.py`, Perl ROUGE-1.5.5 + BERTScore), statistics (`bootstrap.py`, `seed_summary.py`), faithfulness (`factuality.py`, `fact_report.py`, `fact_matched.py`), efficiency (`profile_v2.py`), length control (`length_match.py`), examples (`example_dump.py`) |
| `hyre/llm/` | fine-tuning and decoding of the Qwen3 baselines (`llm_sft.py`, `llm_infer.py`, prompts in `llm_data.py`) |
| `hyre/run/` | resumable pipelines that produce every table of the paper (see below); edit only `run/config.sh` |
| `hyre/configs/` | base arguments per dataset (see `hyre/configs/README.md`) |
| `hyre/finetune_led.py` | fine-tuning of LED-large on Gov-Report and BookSum (the LED-init of these datasets) |
| repository root | the LED encoder–decoder, diffusion utilities and dataloader shared with the previous version (HyRe-DDPM); `main_fast.py` and `inference_main_em_ddim_cfg.py` are the **previous** model, kept for reference |

## Installation

```bash
pip install -r hyre/requirements.txt
```
Datasets: arXiv and PubMed from [armancohan/long-summarization](https://github.com/armancohan/long-summarization)
(`<split>.txt`, one json per line with `article_text`/`abstract_text`); Gov-Report and BookSum (chapter level) as
`<split>.jsonl` with `source`/`target`. The Perl ROUGE-1.5.5 (as used in the paper) needs Perl and `DB_File`.

Then set the paths in `hyre/run/config.sh` (or as environment variables: `DATA_ROOT`, `MODELS`, `OUT`,
`ROUGE_HOME`, `NLTK`, `BS_MODEL`) and put one `training_args.json` per dataset in `hyre/configs/`.

## Reproducing the paper

All pipelines are resumable (state files in `$OUT/state`), retry with a smaller batch on out-of-memory, and
write a Markdown report in `$OUT`. Run them from `hyre/`, e.g. `GPU_LIST="0 1" bash run/12_pipeline_rp.sh`.

| paper | script | report |
|---|---|---|
| Dataset statistics (Table 1) | `run/25_analysis.sh` | `analysis/DATASET_STATS.md` |
| HyRe (concatenation), LED-init, ablations λd = 0 / λp = 0, 4K decoder window (Tables 4, 6, 13) | `run/12_pipeline_rp.sh` | `PIPELINE_REPORT.md` |
| LED-ft (equal budget), input-independent prefix, >16K inputs, inference cost (Tables 4, 6, 13, 14) | `run/13_pipeline_r3.sh` (`TRACKS="<ds>_ledft <ds>_static <ds>_long <ds>_eff"`) | `PIPELINE_REPORT_R3.md` |
| Fine-tuned Qwen3-0.6B/1.7B (Table 4) | `run/14_pipeline_llm.sh` | `PIPELINE_REPORT_LLM.md` |
| Gated variant (Tables 4, 6) | `run/17_pipeline_gated.sh` | `PIPELINE_REPORT_GATED.md` |
| arXiv/PubMed with tag-free training targets (`--clean_targets 1`), incl. input-independent prefix and λd = 0 | `run/19_pipeline_clean.sh`; LED-ft: `run/13_pipeline_r3.sh` with `LEDFT_SUFFIX=clean LEDFT_EXTRA="--clean_targets 1"` | `PIPELINE_REPORT_CLEAN.md` |
| Three training seeds of HyRe, LED-ft and HyRe without diffusion (Table 5; Sec. VI-A) | `run/22_pipeline_seeds.sh` (`TRACKS="<ds>_main <ds>_ledft booksum_nodiff"`) | `PIPELINE_REPORT_SEEDS.md` |
| Hybrid read: memory only / tokens only (Table 6) | `run/23_pipeline_hybrid.sh` | `PIPELINE_REPORT_HYBRID.md` |
| Sensitivity to k, c and L_p (Table 7) | `run/24_pipeline_sens.sh` | `PIPELINE_REPORT_SENS.md` |
| Results by input length (Table 8) | printed by every comparison (`bootstrap.py --min_src/--max_src`) | |
| Role of the diffusion objective: summarization loss only, λd sweep, stochastic plan v1 (Table 9) and denoiser diagnostics (Table 11, `diffusion_probe.py`) | `run/26_pipeline_diffusion.sh` | `PIPELINE_REPORT_DIFF.md` |
| Stochastic plan v2 and multi-reference evaluation on BookSum (Tables 9c, 10; `multiref_stats.py`, `multiref_eval.py`) | `run/27_pipeline_multiref.sh` | `PIPELINE_REPORT_MULTIREF.md` |
| What the retrieval selects (Table 12) | `run/25_analysis.sh` | `analysis/retrieval_<ds>/RETRIEVAL.md` |
| Faithfulness (Tables 15, 16) | `run/21_fact.sh`, then `python fact_report.py` and `python fact_matched.py` | `FACT_CLEAN.md` |
| Examples (Table 17) | `python example_dump.py` | |
| Length-matched comparison (diagnostic, not in the paper) | `run/16_length_match.sh` | `LENGTH_MATCH.md` |

Evaluation protocol (identical for all systems): beam 4, no-repeat 4-grams, repetition penalty 1.5, length
penalty 1.0, at most 512 new tokens; Perl ROUGE-1.5.5 (`-m -n 2`, Porter stemming), summary-level ROUGE-Lsum
(sentences split with NLTK) and sequence-level ROUGE-L reported separately; BERTScore F1 with
`bert-base-uncased`, layer 8, no IDF, no rescaling; paired bootstrap with 1,000 resamples.

## Train one model

```bash
cd <repository root>
PYTHONPATH=. python hyre/v2/main_v2.py --base_args hyre/configs/booksum/training_args.json \
    --out runs/booksum_hyre --dec_mode frozen --repack 1 --seed 10708
#   gated variant:      --prefix gated --lambda_diff 0
#   without diffusion:  --lambda_diff 0
#   LED-ft control:     --prefix none --dec_mode full --dec_lr 1e-5
#   arXiv/PubMed:       add --clean_targets 1
#   stochastic plan v1: --prefix latent --lambda_reason 0 --lambda_diff 0
#   stochastic plan v2: add --latent_init small --latent_lr_mult 10
#   read memory only:   --read memory      (tokens only: --read tokens)
```

## Previous version

The previous version (HyRe-DDPM) refined the prefix with DDIM at inference. Its training code had issues that
are listed at the top of `hyre/v2/hyre_v2.py` and in Section III-G of the paper; it is kept in the repository
root for reference only.
