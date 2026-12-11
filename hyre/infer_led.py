"""
infer_led.py — evaluates a plain LED checkpoint (e.g. the initialization of HyRe-DDPM,
allenai/led-large-16384-pubmed / -arxiv) on EXACTLY the same inputs, references and decoding as HyRe.

Inputs come from the project's own dataloader (same truncation to 16,384 tokens); token ids that the plain
LED vocabulary does not have (special tokens added for HyRe, e.g. <S>, </S>) are removed from the input.
References are decoded exactly as in infer_no_ddim.py. Output format = infer_no_ddim.py, so rescore.py,
bootstrap.py, length_buckets.py and select_examples.py work unchanged.

Example (inside the PubMed project):
  python hyre_scripts/infer_led.py --ckpt <HyRe ema.pt> --led_path <path>/led-large-16384-pubmed \
      --split test --batch_size 8 --decoding hyre --out outputs/led_init_pubmed
  --led_path defaults to pretrained_primer of the HyRe checkpoint (= the initialization).
"""
import json
import os

import torch as th
from transformers import AutoModelForSeq2SeqLM

import hyre_common as hc


def extra(p):
    p.add_argument("--out", required=True)
    p.add_argument("--led_path", default="", help="default: pretrained_primer from training_args.json")


def main():
    ours, args = hc.parse_args(extra)
    os.makedirs(ours.out, exist_ok=True)
    args, model, diffusion, tok, training_args = hc.load_model(ours, args)   # tokenizer, args, loader settings
    led_path = ours.led_path or args.pretrained_primer
    del model, diffusion
    th.cuda.empty_cache()
    dev = hc.dist_util.dev()
    led = AutoModelForSeq2SeqLM.from_pretrained(led_path).to(dev).eval()
    vocab = led.config.vocab_size
    eos = [led.config.eos_token_id]
    pad = led.config.pad_token_id
    n, t_total = 0, 0.0
    with open(os.path.join(ours.out, "outputs.jsonl"), "w") as f:
        for b in hc.iterate_docs(args, tok, ours):
            ids, am = b["input_ids"], b["attention_mask"]
            rows = []
            for i in range(ids.size(0)):
                keep = (am[i] > 0) & (ids[i] < vocab)
                rows.append(ids[i][keep])
            L = max(r.numel() for r in rows)
            x = th.full((len(rows), L), pad, dtype=ids.dtype, device=dev)
            m = th.zeros((len(rows), L), dtype=am.dtype, device=dev)
            for i, r in enumerate(rows):
                x[i, : r.numel()] = r; m[i, : r.numel()] = 1
            g = th.zeros_like(x)
            if ours.global_attn != "0":            # auto/1: as the LED was fine-tuned
                g[:, 0] = 1
            with hc.Timer() as tm, th.no_grad():
                out = led.generate(input_ids=x, attention_mask=m, global_attention_mask=g,
                                   max_new_tokens=ours.gen_max_len, num_beams=ours.num_beams,
                                   no_repeat_ngram_size=ours.no_repeat_ngram_size,
                                   repetition_penalty=ours.repetition_penalty, min_length=ours.min_length,
                                   length_penalty=ours.length_penalty, eos_token_id=eos, early_stopping=True)
            t_total += tm.dt
            for i in range(out.size(0)):
                f.write(json.dumps({"uid": b["uids"][i], "idx": b["idxs"][i],
                                    "gen": tok.decode(out[i], skip_special_tokens=True),
                                    "ref": hc.decode_ids(tok, b["gt_ids"][i]),
                                    "src_len": int(am[i].sum()), "truncated": int(am[i].sum()) >= ours.max_input_len,
                                    "src_head": tok.decode(ids[i][:200].tolist(), skip_special_tokens=True)},
                                   ensure_ascii=False) + "\n")
            n += out.size(0)
            if n % 200 < out.size(0):
                hc.logger.log(f"{n} docs, {t_total / n:.2f} s/doc")
    json.dump({"led_path": led_path, "n_docs": n, "seconds_per_doc": t_total / max(n, 1),
               "decoding": {k: getattr(ours, k) for k in ["decoding", "num_beams", "gen_max_len", "min_length",
                                                         "length_penalty", "no_repeat_ngram_size", "repetition_penalty"]}},
              open(os.path.join(ours.out, "config.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
