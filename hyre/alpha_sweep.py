"""
alpha_sweep.py — sensitivity to the inference blend  prefix = alpha*s1 + (1-alpha)*z_plan
on a deterministic VALIDATION subset, running DDIM only once per document.

  pass 1 (--stage cache):  DDIM sample s1 and z_plan for each document -> cache/*.pt
  pass 2 (--stage decode): decode every alpha from the cache (beam search only)

Example (500 docs out of ~6.6K validation docs -> stride 13):
  python hyre_scripts/alpha_sweep.py --ckpt .../ema.pt --split valid --stride 13 --max_docs 500 \
      --batch_size 16 --out outputs/arxiv_alpha_val --stage cache
  python hyre_scripts/alpha_sweep.py --ckpt .../ema.pt --split valid --out outputs/arxiv_alpha_val \
      --stage decode --alphas 0 0.05 0.1 0.3 0.5 1.0
Then score each outputs_alpha*.jsonl with rescore.py.
"""
import glob
import json
import os

import torch as th

import hyre_common as hc


def extra(p):
    p.add_argument("--out", required=True)
    p.add_argument("--stage", choices=["cache", "decode"], required=True)
    p.add_argument("--ddim_steps", type=int, default=200)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.3, 0.5, 1.0])


def main():
    ours, args = hc.parse_args(extra)
    cache = os.path.join(ours.out, "cache")
    os.makedirs(cache, exist_ok=True)
    args, model, diffusion, tok, _ = hc.load_model(ours, args)
    inner, encoder, decoder_model = hc.parts(model)
    eos = hc.eos_ids(tok)
    d = inner.input_transformers.led.shared.weight.shape[1]
    prefix_len = getattr(inner, "prefix_length", None) or args.sequence_len

    if ours.stage == "cache":
        sd = hc.spaced(diffusion, ours.ddim_steps)
        n, t = 0, 0.0
        for b_i, b in enumerate(hc.iterate_docs(args, tok, ours)):
            mk = {"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]}
            B = b["input_ids"].size(0)
            with hc.Timer() as tm:
                s1, z = hc.ddim_prefix(sd, model, mk, (B, prefix_len, d))
            t += tm.dt
            th.save({"s1": s1.half().cpu(), "z": z.half().cpu(),
                     "input_ids": b["input_ids"].cpu(), "attention_mask": b["attention_mask"].cpu(),
                     "gt": b["gt_ids"].cpu(), "uids": b["uids"], "idxs": b["idxs"]},
                    os.path.join(cache, f"b{b_i:05d}.pt"))
            n += B
            hc.logger.log(f"cached {n} docs, DDIM {t / n:.2f} s/doc")
        json.dump({"n_docs": n, "ddim_seconds_per_doc": t / max(n, 1), "ddim_steps": ours.ddim_steps},
                  open(os.path.join(ours.out, "cache_info.json"), "w"), indent=2)
        return

    dev = hc.dist_util.dev()
    fast, _ = hc.build_fast_led(inner)
    files = sorted(glob.glob(os.path.join(cache, "b*.pt")))
    for a in ours.alphas:
        path = os.path.join(ours.out, f"outputs_alpha{a:g}.jsonl")
        with open(path, "w") as f:
            for fp in files:
                c = th.load(fp)
                prefix = a * c["s1"].to(dev).float() + (1 - a) * c["z"].to(dev).float()
                am = c["attention_mask"].to(dev)
                enc = hc.fast_encode(fast, c["input_ids"].to(dev), am)
                gen = hc.generate_from_enc(fast, prefix, enc, am, ours, eos)
                for i in range(gen.size(0)):
                    f.write(json.dumps({"uid": c["uids"][i], "idx": c["idxs"][i],
                                        "gen": hc.decode_ids(tok, gen[i].cpu()),
                                        "ref": hc.decode_ids(tok, c["gt"][i]),
                                        "src_len": int(c["attention_mask"][i].sum())}, ensure_ascii=False) + "\n")
        hc.logger.log(f"alpha={a:g} -> {path}")


if __name__ == "__main__":
    main()
