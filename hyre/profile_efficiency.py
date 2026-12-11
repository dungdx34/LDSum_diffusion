"""
profile_efficiency.py — measured latency / peak memory / throughput by input length
for Table "Inference Cost":  LED-large  vs  HyRe-DDPM (alpha=0)  vs  HyRe-DDPM (alpha=0.1, DDIM).

Documents are real test documents with at least L tokens, cut to exactly L tokens, so all
systems see identical inputs. Generation uses the same decoding settings for every system;
the mean number of generated tokens is reported because it drives decoding time.

Example:
  python hyre_scripts/profile_efficiency.py --ckpt .../ema.pt --split test \
      --led_path /path/to/led-large-pubmed-finetuned \
      --lengths 2048 4096 8192 16384 --n_per_len 20 --n_ddim 5 --throughput_bs 8 \
      --out outputs/efficiency_govreport
Run on a dataset with long documents (Gov-Report / BookSum) so the 16K bucket is populated.
"""
import json
import os

import torch as th
from transformers import AutoModelForSeq2SeqLM

import hyre_common as hc


def extra(p):
    p.add_argument("--out", required=True)
    p.add_argument("--led_path", default="", help="local path of the fine-tuned LED-large baseline")
    p.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096, 8192, 16384])
    p.add_argument("--n_per_len", type=int, default=20)
    p.add_argument("--n_ddim", type=int, default=5, help="docs per length for the slow alpha>0 path (0 = skip)")
    p.add_argument("--ddim_steps", type=int, default=200)
    p.add_argument("--alpha_ddim", type=float, default=0.1)
    p.add_argument("--throughput_bs", type=int, default=8)
    p.add_argument("--warmup", type=int, default=2)


def collect(args, tok, ours):
    """Pick up to n_per_len documents with >= L real tokens for each L."""
    pools = {L: [] for L in ours.lengths}
    for b in hc.iterate_docs(args, tok, ours):
        for i in range(b["input_ids"].size(0)):
            n = int(b["attention_mask"][i].sum())
            for L in ours.lengths:
                if n >= L and len(pools[L]) < ours.n_per_len:
                    pools[L].append(b["input_ids"][i, :L].clone())
        if all(len(v) >= ours.n_per_len for v in pools.values()):
            break
    return pools


def measure(fn, inputs, warmup):
    for x in inputs[:warmup]:
        fn(x)
    th.cuda.reset_peak_memory_stats()
    base = th.cuda.memory_allocated()
    times, toks = [], []
    for x in inputs:
        with hc.Timer() as tm:
            out = fn(x)
        times.append(tm.dt)
        toks.append(out.size(1))
    return {"n": len(inputs), "sec_per_doc_mean": sum(times) / len(times),
            "sec_per_doc_median": sorted(times)[len(times) // 2],
            # both models stay on the GPU, so report activation memory above the resident weights;
            # add the system's own weight size (weights_GB below) for its total peak memory
            "peak_activation_GB": (th.cuda.max_memory_allocated() - base) / 2**30,
            "mean_generated_tokens": sum(toks) / len(toks)}


def main():
    ours, args = hc.parse_args(extra)
    os.makedirs(ours.out, exist_ok=True)
    args, model, diffusion, tok, training_args = hc.load_model(ours, args)
    inner, encoder, decoder_model = hc.parts(model)
    eos = hc.eos_ids(tok)
    d = inner.input_transformers.led.shared.weight.shape[1]
    prefix_len = getattr(inner, "prefix_length", None) or args.sequence_len
    sd = hc.spaced(diffusion, ours.ddim_steps) if ours.n_ddim > 0 else None
    dev = hc.dist_util.dev()

    led = None
    if ours.led_path:
        led = AutoModelForSeq2SeqLM.from_pretrained(ours.led_path).to(dev).eval()

    fast, _ = hc.build_fast_led(inner)        # same weights, Hugging Face LED (verified in infer_no_ddim.py)

    def hyre(x, alpha=0.0):
        ids = x.unsqueeze(0).to(dev) if x.dim() == 1 else x.to(dev)
        am = th.ones_like(ids)
        mk = {"input_ids": ids, "attention_mask": am}
        enc = hc.fast_encode(fast, ids, am)
        z = hc.zplan_from_encoder(inner, enc, am)
        if z is None:
            z = hc.zplan_single_pass(model, diffusion, mk, ids.size(0), prefix_len, d)
        if alpha > 0:
            s1, _ = hc.ddim_prefix(sd, model, mk, (ids.size(0), prefix_len, d))
            z = alpha * s1 + (1 - alpha) * z
        return hc.generate_from_enc(fast, z, enc, am, ours, eos)

    @th.no_grad()
    def led_fn(x):
        ids = x.unsqueeze(0).to(dev) if x.dim() == 1 else x.to(dev)
        am = th.ones_like(ids)
        g = th.zeros_like(ids); g[:, 0] = 1
        return led.generate(input_ids=ids, attention_mask=am, global_attention_mask=g,
                            max_new_tokens=ours.gen_max_len, num_beams=ours.num_beams,
                            no_repeat_ngram_size=ours.no_repeat_ngram_size,
                            repetition_penalty=ours.repetition_penalty, early_stopping=True)

    wgb = lambda m: sum(p.numel() * p.element_size() for p in m.parameters()) / 2**30
    weights = {"hyre_GB": wgb(inner), "led_GB": wgb(led) if led is not None else None}
    pools = collect(args, tok, ours)
    res = {"gpu": th.cuda.get_device_name(0), "prefix_len": prefix_len, "ddim_steps": ours.ddim_steps,
           "decoding": {k: getattr(ours, k) for k in ["num_beams", "no_repeat_ngram_size", "repetition_penalty", "gen_max_len"]},
           "weights": weights, "by_length": {}}
    for L, xs in pools.items():
        if not xs:
            hc.logger.log(f"no document with >= {L} tokens; skipping"); continue
        r = {"n_docs_available": len(xs)}
        with th.no_grad():
            r["hyre_alpha0"] = measure(hyre, xs, ours.warmup)
            if led is not None:
                r["led_large"] = measure(led_fn, xs, ours.warmup)
            if ours.n_ddim > 0:
                r[f"hyre_alpha{ours.alpha_ddim:g}_ddim{ours.ddim_steps}"] = measure(
                    lambda x: hyre(x, ours.alpha_ddim), xs[: ours.n_ddim], min(1, ours.warmup))
            # throughput: docs/s with a batch of equal-length inputs
            if len(xs) >= ours.throughput_bs:
                batch = th.stack(xs[: ours.throughput_bs])
                with hc.Timer() as tm:
                    hyre(batch)
                r["hyre_alpha0_throughput_docs_per_s"] = ours.throughput_bs / tm.dt
                if led is not None:
                    with hc.Timer() as tm:
                        led_fn(batch)
                    r["led_large_throughput_docs_per_s"] = ours.throughput_bs / tm.dt
        res["by_length"][L] = r
        hc.logger.log(f"L={L}: {json.dumps(r)}")
        json.dump(res, open(os.path.join(ours.out, "efficiency.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
