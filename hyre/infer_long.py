"""
infer_long.py — inputs LONGER than 16K tokens (R4: ">20K request unaddressed"; R5-1).

The decoder of LED-large reads at most 16,384 source positions. Here the documents are read in full (up to
--long_len tokens, windowed encoding: long_util.py) and the memory/plan module can retrieve from ALL of it,
while the decoder still cross-attends only to the first --dec_window states (+ the prefix).

One encoder pass per batch, several systems decoded from the same states (all on the same documents):
  mem<N>   prefix from a memory over the first N source tokens       (N = 0: the whole document)
  none     no prefix: the decoder sees only the first dec_window states (= plain LED for dec_window 16384)

Defaults: --mem_windows "16384 0" --no_prefix 1, i.e. memory as trained (16K) / memory over the whole
document / no memory. Only documents with more than --min_src real tokens are decoded (default: > 16,384,
the documents LED truncates). Each system goes to <out>/<system>/outputs.jsonl (same format as
infer_no_ddim.py; "src_len" = the FULL length of the document), so rescore.py and bootstrap.py
(--min_src/--max_src buckets) work unchanged.

  python infer_long.py --ckpt <v2 ema ckpt> --split test --long_len 65536 --batch_size 4 --out <dir>
"""
import json
import os

import torch as th

import hyre_common as hc
import long_util


def extra(p):
    p.add_argument("--out", required=True)
    p.add_argument("--long_len", type=int, default=65536, help="tokens read from each document")
    p.add_argument("--enc_window", type=int, default=16384)
    p.add_argument("--dec_window", type=int, default=-1, help="-1: the checkpoint's direct_len, else 16384")
    p.add_argument("--mem_windows", type=int, nargs="+", default=[16384, 0])
    p.add_argument("--no_prefix", type=int, default=1)
    p.add_argument("--min_src", type=int, default=16385, help="decode only documents with at least this many tokens")
    p.add_argument("--top_k", type=int, default=0, help="chunks retrieved by the memory; 0 = as trained")


def main():
    ours, args = hc.parse_args(extra)
    os.makedirs(ours.out, exist_ok=True)
    args, model, diffusion, tok, ta = hc.load_model(ours, args)       # model built for the usual 16K
    if not hc.IS_V2:
        raise SystemExit("infer_long.py needs a v2 checkpoint")
    inner, _, _ = hc.parts(model)
    fast = inner.input_transformers
    fast.config.use_cache = True
    cfg2 = ta.get("hyre_v2") or {}
    import hyre_v2
    eos = hc.eos_ids(tok)
    vocab, pad = fast.config.vocab_size, fast.config.pad_token_id
    dec_w = ours.dec_window if ours.dec_window > 0 else (int(cfg2.get("direct_len", 0)) or 16384)
    if ours.top_k > 0:
        inner.plan.top_k = ours.top_k
    args.max_length_input = ours.long_len           # only the loader reads longer documents
    pairs = [(f"mem{w}" if w > 0 else "memall", w) for w in ours.mem_windows]
    if ours.no_prefix:
        pairs.append(("none", None))
    if cfg2.get("prefix") == "none":                 # control trained without prefix: only "none" exists
        pairs = [("none", None)]
    elif cfg2.get("prefix") == "static":             # input-independent prefix: one prefixed system is enough
        pairs = [("static", 0)] + [p for p in pairs if p[0] == "none"]
    systems = [s for s, _ in pairs]
    files = {}
    for s in systems:
        os.makedirs(os.path.join(ours.out, s), exist_ok=True)
        files[s] = open(os.path.join(ours.out, s, "outputs.jsonl"), "w")
    n, n_seen, lens, t = 0, 0, [], {s: 0.0 for s in systems}
    for b in hc.iterate_docs(args, tok, ours):
        ids, am = hyre_v2.repack(b["input_ids"], b["attention_mask"], vocab, pad)
        full = long_util.real_lengths(ids, am, vocab)
        n_seen += ids.size(0)
        keep = (full >= ours.min_src).nonzero().flatten()
        if keep.numel() == 0:
            continue
        ids, am = hyre_v2.repack(ids[keep], am[keep], vocab, pad)
        full = full[keep]
        with th.no_grad():
            enc = long_util.encode_windowed(fast, ids, am, ours.enc_window, bool(cfg2.get("global_attn", True)))
            enc_d, am_d = enc[:, :dec_w], am[:, :dec_w]
            gens = {}
            for s, w in pairs:
                with hc.Timer() as tm:
                    if s == "none":
                        prefix = enc.new_zeros(enc.size(0), 0, enc.size(2))
                    else:
                        L = enc.size(1) if w == 0 else min(w, enc.size(1))
                        prefix = inner.compute_prefix(enc[:, :L], am[:, :L])[0]
                    gens[s] = hc.generate_from_enc(fast, prefix, enc_d, am_d, ours, eos)
                t[s] += tm.dt
        for j, i in enumerate(keep.tolist()):
            for s in systems:
                files[s].write(json.dumps({
                    "uid": b["uids"][i], "idx": b["idxs"][i], "gen": hc.decode_ids(tok, gens[s][j].cpu()),
                    "ref": hc.decode_ids(tok, b["gt_ids"][i]), "src_len": int(full[j]),
                    "truncated": int(full[j]) >= ours.long_len - 2, "dec_window": dec_w,
                    "src_head": tok.decode(ids[j][:200].tolist(), skip_special_tokens=True)}, ensure_ascii=False) + "\n")
            lens.append(int(full[j]))
        n += keep.numel()
        hc.logger.log(f"{n} long documents decoded ({n_seen} read)")
    for f in files.values():
        f.close()
    lens.sort()
    info = {"ckpt": ours.ckpt, "systems": systems, "dec_window": dec_w, "long_len": ours.long_len,
            "enc_window": ours.enc_window, "top_k": inner.plan.top_k, "min_src": ours.min_src,
            "n_docs_read": n_seen, "n_long_docs": n, "seconds_per_doc": {s: v / max(n, 1) for s, v in t.items()},
            "src_len": {"min": lens[0] if lens else None, "median": lens[len(lens) // 2] if lens else None,
                        "max": lens[-1] if lens else None,
                        "n_ge_20480": sum(x >= 20480 for x in lens), "n_ge_32768": sum(x >= 32768 for x in lens),
                        "n_capped_at_long_len": sum(x >= ours.long_len - 2 for x in lens)}}
    for s in systems:
        json.dump(info, open(os.path.join(ours.out, s, "config.json"), "w"), indent=2)
    json.dump(info, open(os.path.join(ours.out, "long_info.json"), "w"), indent=2)
    hc.logger.log(json.dumps(info))


if __name__ == "__main__":
    main()
