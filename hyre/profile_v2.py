"""
profile_v2.py — measured inference cost of the v2 model by input length (R4 "efficiency claims are unsupported",
R5-2 "inference time, peak memory, hardware, breakdown of all components").

Systems (same documents, same decoding settings; one GPU, nothing else running on it):
  led          plain LED-large (the initialisation, Hugging Face generate), input cut to 16K as LED requires
  led_trunc    plain LED-large with the input cut to --dec_window (only if the checkpoint has direct_len > 0)
  ours         the v2 checkpoint: encoder (windowed beyond 16K) -> memory/plan -> decoder over [prefix; first
               dec_window states]
For `ours` the time is split into encoder / plan (memory build + retrieval + resampler) / decoding.
Peak memory = torch.cuda.max_memory_allocated during the call (weights of BOTH models are resident; their
sizes are reported, so "activation" = peak - resident weights).

Input of length L: a real test document with >= L tokens cut to L; if there are not enough such documents,
consecutive test documents are concatenated (timing does not depend on content; the count of each is reported).

  python profile_v2.py --ckpt <v2 ema ckpt> --split test --lengths 2048 4096 8192 16384 32768 \
      --n_per_len 20 --throughput_bs 8 --out <dir>
"""
import json
import time
import os

import torch as th
from transformers import AutoModelForSeq2SeqLM

import hyre_common as hc
import long_util


def extra(p):
    p.add_argument("--out", required=True)
    p.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096, 8192, 16384, 32768])
    p.add_argument("--n_per_len", type=int, default=20)
    p.add_argument("--throughput_bs", type=int, default=8)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--long_len", type=int, default=65536)
    p.add_argument("--enc_window", type=int, default=16384)
    p.add_argument("--skip_led", type=int, default=0)


def collect(args, tok, ours, vocab, pad):
    import hyre_v2
    Lmax = max(ours.lengths)
    real = {L: [] for L in ours.lengths}
    stream, cat = [], {L: [] for L in ours.lengths}
    for b in hc.iterate_docs(args, tok, ours):
        ids, am = hyre_v2.repack(b["input_ids"], b["attention_mask"], vocab, pad)
        for i in range(ids.size(0)):
            r = ids[i][am[i] > 0].cpu()
            for L in ours.lengths:
                if r.numel() >= L and len(real[L]) < ours.n_per_len:
                    real[L].append(r[:L].clone())
            if len(stream) < 4 * Lmax * ours.n_per_len:
                stream.extend(r[1:-1].tolist())          # without <s> ... </s>
        if all(len(v) >= ours.n_per_len for v in real.values()):
            break
    bos, eos = tok.bos_token_id, tok.eos_token_id
    pos = 0
    for L in ours.lengths:
        while len(real[L]) + len(cat[L]) < ours.n_per_len and pos + L - 2 <= len(stream):
            cat[L].append(th.tensor([bos] + stream[pos:pos + L - 2] + [eos]))
            pos += L - 2
    return {L: real[L] + cat[L] for L in ours.lengths}, {L: {"real": len(real[L]), "concatenated": len(cat[L])}
                                                          for L in ours.lengths}


def main():
    ours, args = hc.parse_args(extra)
    os.makedirs(ours.out, exist_ok=True)
    args, model, diffusion, tok, ta = hc.load_model(ours, args)
    if not hc.IS_V2:
        raise SystemExit("profile_v2.py needs a v2 checkpoint")
    inner, _, _ = hc.parts(model)
    fast = inner.input_transformers
    fast.config.use_cache = True
    cfg2 = ta.get("hyre_v2") or {}
    dev = hc.dist_util.dev()
    vocab, pad = fast.config.vocab_size, fast.config.pad_token_id
    dec_w = int(cfg2.get("direct_len", 0)) or 16384
    gattn = bool(cfg2.get("global_attn", True))
    eos = hc.eos_ids(tok)
    args.max_length_input = ours.long_len
    led = None if ours.skip_led else AutoModelForSeq2SeqLM.from_pretrained(ta["pretrained_primer"]).to(dev).eval()
    gen_kw = dict(max_new_tokens=ours.gen_max_len, num_beams=ours.num_beams, no_repeat_ngram_size=ours.no_repeat_ngram_size,
                  repetition_penalty=ours.repetition_penalty, min_length=ours.min_length,
                  length_penalty=ours.length_penalty, early_stopping=True)
    sync = th.cuda.synchronize

    def ours_fn(x, parts=None):
        x = x.to(dev)
        am = th.ones_like(x)
        sync(); t0 = time.perf_counter()
        enc = long_util.encode_windowed(fast, x, am, ours.enc_window, gattn)
        sync(); t1 = time.perf_counter()
        prefix = inner.compute_prefix(enc, am)[0] if cfg2.get("prefix", "plan") != "none" else enc[:, :0]
        sync(); t2 = time.perf_counter()
        out = hc.generate_from_enc(fast, prefix, enc[:, :dec_w], am[:, :dec_w], ours, eos)
        sync(); t3 = time.perf_counter()
        if parts is not None:
            for k, v in (("encoder", t1 - t0), ("plan", t2 - t1), ("decode", t3 - t2)):
                parts[k] = parts.get(k, 0.0) + v
        return out

    def led_fn(x, cut=16384):
        x = x[..., :cut].to(dev)
        am = th.ones_like(x)
        g = th.zeros_like(x); g[..., 0] = 1
        return led.generate(input_ids=x, attention_mask=am, global_attention_mask=g, eos_token_id=[led.config.eos_token_id],
                            **gen_kw)

    def measure(fn, xs, with_parts=False):
        for x in xs[: ours.warmup]:
            fn(x[None])
        th.cuda.reset_peak_memory_stats()
        times, toks, parts = [], [], {}
        for x in xs:
            with hc.Timer() as tm:
                out = fn(x[None], parts) if with_parts else fn(x[None])
            times.append(tm.dt); toks.append(out.size(1))
        r = {"n": len(xs), "sec_per_doc_mean": sum(times) / len(times), "sec_per_doc_median": sorted(times)[len(times) // 2],
             "peak_mem_GB": th.cuda.max_memory_allocated() / 2**30, "mean_generated_tokens": sum(toks) / len(toks)}
        if parts:
            r["breakdown_sec_per_doc"] = {k: v / len(xs) for k, v in parts.items()}
        if len(xs) >= ours.throughput_bs:
            batch = th.stack(xs[: ours.throughput_bs])
            th.cuda.reset_peak_memory_stats()
            with hc.Timer() as tm:
                fn(batch)
            r["throughput_docs_per_s"] = ours.throughput_bs / tm.dt
            r["peak_mem_GB_batch"] = th.cuda.max_memory_allocated() / 2**30
        return r

    wgb = lambda m: sum(p.numel() * p.element_size() for p in m.parameters()) / 2**30
    n_plan = sum(p.numel() for p in inner.plan.parameters())
    pools, src = collect(args, tok, ours, vocab, pad)
    res = {"gpu": th.cuda.get_device_name(0), "torch": th.__version__, "ckpt": ours.ckpt, "dec_window": dec_w,
           "prefix": cfg2.get("prefix", "plan"), "n_prefix": cfg2.get("n_queries"), "top_k": cfg2.get("top_k"),
           "chunk_size": cfg2.get("chunk_size"), "plan_params_M": n_plan / 1e6,
           "weights_GB": {"ours_total_resident": wgb(inner), "led": wgb(led) if led is not None else None},
           "dtype": str(next(fast.parameters()).dtype), "tf32": th.backends.cuda.matmul.allow_tf32,
           "decoding": gen_kw, "inputs": src, "by_length": {}}
    for L, xs in pools.items():
        if not xs:
            hc.logger.log(f"L={L}: no input"); continue
        r = {}
        with th.no_grad():
            r["ours"] = measure(ours_fn, xs, with_parts=True)
            if led is not None:
                r["led"] = measure(led_fn, xs)
                if dec_w < 16384:
                    r[f"led_trunc{dec_w}"] = measure(lambda x: led_fn(x, dec_w), xs)
        res["by_length"][L] = r
        hc.logger.log(f"L={L}: {json.dumps(r)}")
        json.dump(res, open(os.path.join(ours.out, "efficiency.json"), "w"), indent=2)

    # markdown table
    rows = ["| input tokens | system | s/doc | encoder | plan | decode | peak GB (bs 1) | docs/s (bs %d) | peak GB (bs %d) | gen tokens |"
            % (ours.throughput_bs, ours.throughput_bs), "|---|---|---|---|---|---|---|---|---|---|"]
    for L, r in res["by_length"].items():
        for name, m in r.items():
            bd = m.get("breakdown_sec_per_doc", {})
            f = lambda k: f"{bd[k]:.3f}" if k in bd else "–"
            rows.append(f"| {L} | {name} | {m['sec_per_doc_mean']:.3f} | {f('encoder')} | {f('plan')} | {f('decode')} | "
                        f"{m['peak_mem_GB']:.2f} | {m.get('throughput_docs_per_s', float('nan')):.2f} | "
                        f"{m.get('peak_mem_GB_batch', float('nan')):.2f} | {m['mean_generated_tokens']:.0f} |")
    hdr = (f"GPU {res['gpu']}, torch {res['torch']}, {res['dtype']}, beam {ours.num_beams}, max {ours.gen_max_len} new tokens; "
           f"decoder window {dec_w}; plan {n_plan / 1e6:.1f}M params, {cfg2.get('n_queries')} prefix vectors, top-k "
           f"{cfg2.get('top_k')} x {cfg2.get('chunk_size')}-token chunks; resident weights: ours "
           f"{res['weights_GB']['ours_total_resident']:.2f} GB, LED {res['weights_GB']['led'] or 0:.2f} GB; inputs {src}")
    open(os.path.join(ours.out, "EFFICIENCY.md"), "w").write(hdr + "\n\n" + "\n".join(rows) + "\n")
    print(hdr); print("\n".join(rows))


if __name__ == "__main__":
    main()
