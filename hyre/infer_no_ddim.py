"""
infer_no_ddim.py — HyRe-DDPM inference with prefix = z_plan (alpha = 0), no reverse diffusion.

What it gives you (paper TODOs):
  * outputs on the FULL split, each document exactly once (detects loader wrap-around)
  * --check_allclose N : on the first N batches also runs the original DDIM loop and reports
    max |z_plan_single_pass - z_plan_ddim| and whether the decoded summaries are identical
  * config.json        : backbone, parameter counts, diffusion settings, true prefix length L_p
  * per-document fields: uid, idx, gen, ref, src_len, truncated, ref_len, src_head
  * timing             : seconds per document for the whole pipeline

Usage (from the repo root):
  python hyre_scripts/infer_no_ddim.py --ckpt /path/ema_0.9999_020000.pt --split test \
      --batch_size 8 --out outputs/pubmed_alpha0 --check_allclose 3
"""
import json
import os

import torch as th

import hyre_common as hc


def extra(p):
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--check_allclose", type=int, default=0, help="number of batches to compare with the DDIM path")
    p.add_argument("--ddim_steps", type=int, default=200)
    p.add_argument("--alpha", type=float, default=0.0, help=">0 runs DDIM for every batch (slow)")
    p.add_argument("--slow", action="store_true", help="use the project's own LED code for encoding/generation "
                   "(about 50x slower); default: Hugging Face LED with the same weights, verified on the first batch")
    p.add_argument("--direct_len", type=int, default=-1,
                   help="decoder sees only the first N encoded source tokens (+ prefix); -1 = as trained (v2 cfg), "
                        "0 = all. With --prefix_mode none this is the matched 'no memory' baseline")
    p.add_argument("--repack", choices=["auto", "0", "1"], default="auto",
                   help="encode only the real tokens (as LED generate()); auto = as the v2 checkpoint was trained")
    p.add_argument("--prefix_mode", choices=["zplan", "none", "zeros"], default="zplan",
                   help="diagnostic: none = decoder sees only the encoder states (no prefix); zeros = zero prefix")


def main():
    ours, args = hc.parse_args(extra)
    os.makedirs(ours.out, exist_ok=True)
    args, model, diffusion, tok, training_args = hc.load_model(ours, args)
    inner, encoder, decoder_model = hc.parts(model)
    eos = hc.eos_ids(tok)
    d = inner.input_transformers.led.shared.weight.shape[1]
    prefix_len = getattr(inner, "prefix_length", None) or args.sequence_len
    sd = hc.spaced(diffusion, ours.ddim_steps) if (ours.check_allclose or ours.alpha > 0) else None

    cfg = hc.report_config(model, training_args, tok)
    cfg.update({"inference": vars(ours), "eos_ids": eos, "prefix_len_used": prefix_len,
                "global_attn_used": hc.GLOBAL_ATTN, "hyre_v2": training_args.get("hyre_v2")})
    fast = None
    if hc.IS_V2 and (training_args.get("hyre_v2") or {}).get("prefix") == "none" and ours.prefix_mode != "none":
        hc.logger.log("v2 checkpoint trained WITHOUT prefix (matched control): using --prefix_mode none")
        ours.prefix_mode = "none"
    if hc.IS_V2:
        if ours.alpha > 0 or ours.check_allclose or ours.slow:
            raise SystemExit("v2 checkpoints: alpha=0 only (no reverse diffusion), no --check_allclose / --slow")
        fast = inner.input_transformers            # v2 already runs on Hugging Face LED
        fast.config.use_cache = True
        cfg["fast_led_load"] = "v2: model is Hugging Face LED"
    elif not ours.slow:
        fast, load_info = hc.build_fast_led(inner)
        cfg["fast_led_load"] = load_info
        if load_info["missing_relevant"]:
            raise SystemExit(f"fast LED does not match the project's LED (missing {load_info['missing_relevant'][:5]}); "
                             f"rerun with --slow")
    fast_checked = ours.slow or hc.IS_V2
    dlen = ours.direct_len if ours.direct_len >= 0 else int((training_args.get("hyre_v2") or {}).get("direct_len", 0))
    if dlen > 0 and fast is None:
        raise SystemExit("--direct_len needs the fast (Hugging Face LED) path")
    cfg["direct_len_used"] = dlen

    out_path = os.path.join(ours.out, "outputs.jsonl")
    fout = open(out_path, "w")
    n_docs, t_total, checks = 0, 0.0, []
    zplan_shape = None

    rp = hc.IS_V2 and bool(getattr(inner, "v2_cfg", {}).get("repack"))
    if ours.repack in ("0", "1"):
        rp = ours.repack == "1"
    cfg["repack_used"] = rp
    for b_i, b in enumerate(hc.iterate_docs(args, tok, ours)):
        if rp:
            import hyre_v2
            ids_r, am_r = hyre_v2.repack(b["input_ids"], b["attention_mask"], inner.input_transformers.config.vocab_size,
                                         inner.input_transformers.config.pad_token_id)
            b = dict(b, input_ids=ids_r, attention_mask=am_r)
        mk = {"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]}
        B = b["input_ids"].size(0)
        if not fast_checked:
            v = hc.verify_fast(model, diffusion, inner, encoder, decoder_model, fast, b, prefix_len, d, ours, eos, tok)
            cfg["fast_led_verification"] = v
            hc.logger.log(f"[fast] verification vs project code: {v}")
            if v["identical_summaries"] < v["n"] or v["max_abs_diff_zplan"] > 1e-3:
                raise SystemExit("fast path differs from the project code; rerun with --slow (and send this log)")
            fast_checked = True
        with hc.Timer() as tm:
            if fast is not None:
                enc = hc.fast_encode(fast, b["input_ids"], b["attention_mask"])
                if os.environ.get("HYRE_LATENT_INFER") == "posterior":   # oracle latent from the reference
                    object.__setattr__(inner, "_latent_ref", b["gt_ids"])
                z = hc.zplan_from_encoder(inner, enc, b["attention_mask"])
                if z is None:
                    z = hc.zplan_single_pass(model, diffusion, mk, B, prefix_len, d)
            else:
                z = hc.zplan_single_pass(model, diffusion, mk, B, prefix_len, d)
            if ours.alpha > 0:
                s1, _ = hc.ddim_prefix(sd, model, mk, (B, prefix_len, d))
                prefix = ours.alpha * s1 + (1 - ours.alpha) * z
            else:
                prefix = z
            if ours.prefix_mode == "none":
                prefix = z[:, :0]
            elif ours.prefix_mode == "zeros":
                prefix = th.zeros_like(z)
            if fast is not None:
                am_dec = b["attention_mask"]
                if dlen > 0:
                    enc, am_dec = enc[:, :dlen], am_dec[:, :dlen]
                gen = hc.generate_from_enc(fast, prefix, enc, am_dec, ours, eos)
            else:
                gen = hc.generate(encoder, decoder_model, prefix, b["input_ids"], b["attention_mask"], ours, eos)
        t_total += tm.dt
        zplan_shape = list(z.shape)

        if b_i < ours.check_allclose:
            s1, z_ddim = hc.ddim_prefix(sd, model, mk, (B, prefix_len, d))
            diff = (z.float() - z_ddim.float()).abs().max().item()
            gen_ddim = hc.generate(encoder, decoder_model, z_ddim, b["input_ids"], b["attention_mask"], ours, eos)
            same = [hc.decode_ids(tok, a.cpu()) == hc.decode_ids(tok, c.cpu()) for a, c in zip(gen, gen_ddim)]
            checks.append({"batch": b_i, "max_abs_diff_zplan": diff, "identical_summaries": sum(same), "batch_size": B})
            hc.logger.log(f"[allclose] batch {b_i}: max|dz|={diff:.3e}, identical outputs {sum(same)}/{B}")

        for i in range(B):
            src_len = int(b["attention_mask"][i].sum().item())
            ref_ids = b["gt_ids"][i]
            rec = {
                "uid": b["uids"][i], "idx": b["idxs"][i],
                "gen": hc.decode_ids(tok, gen[i].cpu()),
                "ref": hc.decode_ids(tok, ref_ids),
                "src_len": src_len,
                "truncated": src_len >= ours.max_input_len,
                "ref_len": int((ref_ids > 2).sum().item()),
                "gen_len": int((gen[i] > 2).sum().item()),
                "ref_len_cap": int(ref_ids.numel()),
                "src_head": tok.decode(b["input_ids"][i][:200].tolist(), skip_special_tokens=True),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n_docs += B
        if b_i % 10 == 0:
            hc.logger.log(f"{n_docs} docs, {t_total / max(n_docs, 1):.2f} s/doc")
    fout.close()

    # reference truncation check: if many references fill the whole label tensor, they were truncated
    recs = [json.loads(l) for l in open(out_path)]
    capped = sum(r["ref_len"] >= r["ref_len_cap"] - 2 for r in recs)
    cfg.update({
        "n_docs": n_docs, "n_unique": len({r["uid"] for r in recs}),
        "seconds_per_doc": t_total / max(n_docs, 1),
        "zplan_shape_last_batch": zplan_shape,
        "allclose_checks": checks,
        "mean_src_len": sum(r["src_len"] for r in recs) / max(len(recs), 1),
        "share_truncated_src": sum(r["truncated"] for r in recs) / max(len(recs), 1),
        "mean_ref_len_tokens": sum(r["ref_len"] for r in recs) / max(len(recs), 1),
        "ref_label_cap_tokens": max((r["ref_len_cap"] for r in recs), default=None),
        "mean_gen_len_tokens": sum(r.get("gen_len", 0) for r in recs) / max(len(recs), 1),
        "share_gen_hitting_max_len": sum(r.get("gen_len", 0) >= ours.gen_max_len - 2 for r in recs) / max(len(recs), 1),
        "share_refs_hitting_label_cap": capped / max(len(recs), 1),
    })
    json.dump(cfg, open(os.path.join(ours.out, "config.json"), "w"), indent=2, default=str)
    hc.logger.log(json.dumps({k: cfg[k] for k in ["n_docs", "n_unique", "seconds_per_doc", "zplan_shape_last_batch",
                                                  "share_truncated_src", "share_refs_hitting_label_cap"]}))
    if capped / max(len(recs), 1) > 0.05:
        hc.logger.log("WARNING: >5% of references fill the label tensor -> references are probably TRUNCATED. "
                      "Score against the raw dataset references (rescore.py --raw_refs).")


if __name__ == "__main__":
    main()
