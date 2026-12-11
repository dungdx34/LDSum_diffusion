"""
diffusion_probe.py — why does the auxiliary diffusion loss not help? Two diagnostics on a TRAINED HyRe checkpoint
(trained with lambda_diff > 0), no training, no decoding.

 A  "does the denoiser use the plan?"  For each document and noise level t, the epsilon loss of the denoiser with
    (real)          the document's own plan Z and prefix P,
    (plan_shuffled) Z and P of another document of the batch, the document's own source,
    (plan_removed)  no plan (Z = 0, no prefix keys), the document's own source,
    (all_shuffled)  plan AND source of another document.
    Same x_0, noise and t in all conditions. If plan_shuffled ~ real, the diffusion loss gives the plan almost no
    document-specific signal. For comparison, the same is measured for the teacher-forced summarization loss
    (ar_real / ar_plan_shuffled / ar_no_prefix) and for the plan regression (plan_mse_real / plan_mse_shuffled).

 B  "do the losses pull the plan in the same direction?"  Per document, the gradients of L_AR, L_plan and L_diff
    (t ~ U[0, T), as in training) with respect to the parameters of the plan module (the only parameters they
    share); cosine between them, norms (with the training weights), by noise level, and the cosine of the gradients
    summed over all documents.

  python diffusion_probe.py --ckpt <train dir>/ema_0.999_001500.pt --split validation --max_docs 400 \
      --batch_size 4 --out $OUT/analysis/diffusion_probe_booksum [--parts A,B]
  (run inside the dataset's project folder, like infer_no_ddim.py)
"""
import csv
import json
import math
import os
import random
import sys

import torch as th
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutput

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "v2"))
import hyre_v2  # noqa: E402

T_GRID = [10, 100, 250, 500, 1000, 1500, 1990]


# ----------------------------------------------------------------------------- shared pieces
def prepare(inner, D, b, tok=None):
    """Encoded source, plan, targets (exactly as in training_losses_v2). Returns a dict."""
    c = inner.v2_cfg
    led = inner.input_transformers
    pad = led.config.pad_token_id
    if c.get("clean_targets"):
        b = dict(b)
        for k in ("decoder_input_ids2", "decoder_input_ids"):
            b[k] = hyre_v2.clean_target_ids(tok, b[k], pad)
    ids, am = b["input_ids"], b["attention_mask"]
    if c.get("repack"):
        ids, am = hyre_v2.repack(ids, am, led.config.vocab_size, pad)
    enc = inner.encode_v2(ids, am)
    labels = b["decoder_input_ids2"].clone()
    labels[labels == pad] = -100
    tgt = b["decoder_input_ids"]
    with th.no_grad():
        x0 = inner.get_embeds(tgt).float()
        x0 = x0 * (5.0 / x0.norm(dim=-1, keepdim=True).clamp(min=5.0))
        std0 = th.as_tensor(D.sqrt_one_minus_alphas_cumprod[0], dtype=x0.dtype, device=x0.device)
        std0 = std0.reshape(1, -1, 1)[:, : x0.size(1)] if std0.dim() > 0 and std0.numel() > 1 else std0.reshape(())
        x_start = x0 + std0 * th.randn_like(x0)
    return dict(enc=enc, am=am, labels=labels, tgt=tgt, x_start=x_start, pad=pad)


def aug(prefix, enc, am):
    if prefix is None:
        return enc, am
    return th.cat([prefix.to(enc.dtype), enc], 1), th.cat([am.new_ones(prefix.shape[:2]), am], 1)


def diff_loss(inner, D, x_start, t, noise, z_emb, enc_aug, attn, tgt, pad):
    """Per-document epsilon loss of the auxiliary denoiser (same computation as training_losses_v2)."""
    from src.modeling.diffusion.nn import timestep_embedding
    led = inner.input_transformers
    Lp = min(z_emb.size(1), x_start.size(1))
    x_t = D.q_sample(x_start, t, noise=noise)[:, :Lp]       # per-token schedules: noise at full length, then cut
    z_emb, tgt, noise = z_emb[:, :Lp], tgt[:, :Lp], noise[:, :Lp]
    temb = inner.time_embed(timestep_embedding(t, inner.in_channels))
    h_in = inner.input_up_proj_dec(x_t.to(z_emb.dtype)) + temb[:, None, :] + inner.v2_zcond(z_emb)
    h_in = inner.dropout(inner.LayerNorm(h_in))
    h = led.led.decoder(inputs_embeds=h_in, attention_mask=(tgt != pad).long(), encoder_hidden_states=enc_aug,
                        encoder_attention_mask=attn, use_cache=False, return_dict=True).last_hidden_state
    eps = inner.v2_eps_head(h).float()
    return ((eps - noise.float()) ** 2).mean((1, 2))


def ar_loss(inner, enc_aug, attn, labels):
    led = inner.input_transformers
    dec_in = hyre_v2.shift_right(labels, led.config.pad_token_id, led.config.decoder_start_token_id)
    out = led(encoder_outputs=BaseModelOutput(last_hidden_state=enc_aug), attention_mask=attn,
              decoder_input_ids=dec_in, use_cache=False, return_dict=True)
    lp = F.cross_entropy(out.logits.float().transpose(1, 2), labels, ignore_index=-100, reduction="none")
    n = (labels != -100).sum(1).clamp(min=1)
    return lp.sum(1) / n


def plan_mse(z_emb, x_start, tgt, pad):
    Lp = min(z_emb.size(1), x_start.size(1))
    m = (tgt[:, :Lp] != pad).float()
    se = ((z_emb[:, :Lp].float() - x_start[:, :Lp]) ** 2).mean(-1)
    return 100.0 * (se * m).sum(1) / m.sum(1).clamp(min=1)


# ----------------------------------------------------------------------------- A
@th.no_grad()
def probe_A(inner, D, b, tok=None, t_grid=T_GRID):
    """Rows (one per document and t) for a batch of >= 2 documents."""
    B = b["input_ids"].size(0)
    if B < 2:
        return []
    p = prepare(inner, D, b, tok)
    enc, am, pad = p["enc"], p["am"], p["pad"]
    prefix, z_emb, _ = inner.compute_prefix(enc, am)
    roll = lambda x: x.roll(1, 0)
    conds = {
        "real": (z_emb, *aug(prefix, enc, am)),
        "plan_shuffled": (roll(z_emb), *aug(roll(prefix), enc, am)),
        "plan_removed": (th.zeros_like(z_emb), enc, am),
        "all_shuffled": (roll(z_emb), *aug(roll(prefix), roll(enc), roll(am))),
    }
    ar = {"ar_real": ar_loss(inner, *aug(prefix, enc, am), p["labels"]),
          "ar_plan_shuffled": ar_loss(inner, *aug(roll(prefix), enc, am), p["labels"]),
          "ar_no_prefix": ar_loss(inner, enc, am, p["labels"])}
    pm = {"plan_mse_real": plan_mse(z_emb, p["x_start"], p["tgt"], pad),
          "plan_mse_shuffled": plan_mse(z_emb, roll(p["x_start"]), roll(p["tgt"]), pad)}
    rows = []
    for t0 in t_grid:
        t = th.full((B,), min(t0, D.num_timesteps - 1), dtype=th.long, device=enc.device)
        noise = th.randn_like(p["x_start"])
        res = {k: diff_loss(inner, D, p["x_start"], t, noise, z, ea, at, p["tgt"], pad) for k, (z, ea, at) in conds.items()}
        for i in range(B):
            r = {"t": t0, "i": i, **{k: float(v[i]) for k, v in res.items()}}
            r.update({k: float(v[i]) for k, v in ar.items()}); r.update({k: float(v[i]) for k, v in pm.items()})
            rows.append(r)
    return rows


# ----------------------------------------------------------------------------- B
def _flat(grads, params):
    return th.cat([(g if g is not None else th.zeros_like(p)).reshape(-1).float() for g, p in zip(grads, params)])


def probe_B(inner, D, b, tok=None):
    """Per-document gradients of L_AR, L_plan, L_diff w.r.t. the plan module. Returns rows and the summed grads."""
    c = inner.v2_cfg
    params = [q for q in inner.plan.parameters() if q.requires_grad]
    rows, sums = [], None
    B = b["input_ids"].size(0)
    for i in range(B):
        bi = {k: v[i: i + 1] for k, v in b.items() if th.is_tensor(v)}
        p = prepare(inner, D, bi, tok)
        enc, am, pad = p["enc"], p["am"], p["pad"]
        prefix, z_emb, _ = inner.compute_prefix(enc, am)
        ea, at = aug(prefix, enc, am)
        t = th.randint(0, D.num_timesteps, (1,), device=enc.device)
        noise = th.randn_like(p["x_start"])
        losses = {"ar": ar_loss(inner, ea, at, p["labels"]).mean(),
                  "plan": plan_mse(z_emb, p["x_start"], p["tgt"], pad).mean(),
                  "diff": diff_loss(inner, D, p["x_start"], t, noise, z_emb, ea, at, p["tgt"], pad).mean()}
        g = {}
        for k, L in losses.items():
            gr = th.autograd.grad(L, params, retain_graph=True, allow_unused=True)
            g[k] = _flat(gr, params)
        w = {"ar": 1.0, "plan": c["lambda_reason"], "diff": c["lambda_diff"]}
        cos = lambda a, bb: float(F.cosine_similarity(g[a][None], g[bb][None]).item())
        r = {"t": int(t), "cos_ar_diff": cos("ar", "diff"), "cos_ar_plan": cos("ar", "plan"), "cos_plan_diff": cos("plan", "diff")}
        for k in g:
            r[f"norm_{k}"] = float(g[k].norm()) * w[k]                        # as weighted in the training loss
            r[f"loss_{k}"] = float(losses[k])
        rows.append(r)
        if sums is None:
            sums = {k: th.zeros_like(v) for k, v in g.items()}
        for k in g:
            sums[k] += g[k]
    return rows, sums


# ----------------------------------------------------------------------------- report
def boot_mean(x, n=1000, seed=0):
    rng = random.Random(seed)
    m = sum(x) / len(x)
    bs = sorted(sum(x[rng.randrange(len(x))] for _ in x) / len(x) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def report(rows_a, rows_b, sums, out, meta):
    L = [f"# Diffusion probe\n\n{json.dumps(meta)}\n"]
    if rows_a:
        L.append("## A. Does the denoiser use the plan?  (epsilon loss, mean over documents; lower = better)\n")
        L.append("| t | real | plan shuffled | plan removed | all shuffled | shuffled - real [95% CI] | relative |")
        L.append("|---|---|---|---|---|---|---|")
        for t in sorted({r["t"] for r in rows_a}):
            rs = [r for r in rows_a if r["t"] == t]
            mean = lambda k: sum(r[k] for r in rs) / len(rs)
            m, lo, hi = boot_mean([r["plan_shuffled"] - r["real"] for r in rs])
            L.append(f"| {t} | {mean('real'):.4f} | {mean('plan_shuffled'):.4f} | {mean('plan_removed'):.4f} | "
                     f"{mean('all_shuffled'):.4f} | {m:+.4f} [{lo:+.4f}, {hi:+.4f}] | {100 * m / mean('real'):+.2f}% |")
        r0 = [r for r in rows_a if r["t"] == rows_a[0]["t"]]       # one row per document
        mean = lambda k: sum(r[k] for r in r0) / len(r0)
        m, lo, hi = boot_mean([r["ar_plan_shuffled"] - r["ar_real"] for r in r0])
        L.append(f"\nSummarization loss (teacher forced, per token): real {mean('ar_real'):.4f}, plan of another document "
                 f"{mean('ar_plan_shuffled'):.4f} (diff {m:+.4f} [{lo:+.4f}, {hi:+.4f}], {100 * m / mean('ar_real'):+.2f}%), "
                 f"no prefix {mean('ar_no_prefix'):.4f}")
        m, lo, hi = boot_mean([r["plan_mse_shuffled"] - r["plan_mse_real"] for r in r0])
        L.append(f"Plan regression: own target {mean('plan_mse_real'):.3f}, another document's target "
                 f"{mean('plan_mse_shuffled'):.3f} (diff {m:+.3f} [{lo:+.3f}, {hi:+.3f}])")
        L.append(f"({len(r0)} documents)")
    if rows_b:
        L.append("\n## B. Do the losses pull the plan in the same direction?  (gradients w.r.t. the plan module)\n")
        mean = lambda rs, k: sum(r[k] for r in rs) / max(len(rs), 1)
        L.append("| t range | docs | cos(AR, diff) | cos(AR, plan) | cos(plan, diff) | norm AR | norm 0.1*plan | norm 0.1*diff |")
        L.append("|---|---|---|---|---|---|---|---|")
        T = max(r["t"] for r in rows_b) + 1
        edges = [0, 100, 500, 1000, 1500, max(T, 2000)]
        for lo_, hi_ in list(zip(edges, edges[1:])) + [(0, max(T, 2000))]:
            rs = [r for r in rows_b if lo_ <= r["t"] < hi_]
            if rs:
                L.append(f"| {lo_}-{hi_ - 1}{' (all)' if (lo_, hi_) == (0, max(T, 2000)) else ''} | {len(rs)} | "
                         f"{mean(rs, 'cos_ar_diff'):+.3f} | {mean(rs, 'cos_ar_plan'):+.3f} | {mean(rs, 'cos_plan_diff'):+.3f} | "
                         f"{mean(rs, 'norm_ar'):.3g} | {mean(rs, 'norm_plan'):.3g} | {mean(rs, 'norm_diff'):.3g} |")
        m, lo, hi = boot_mean([r["cos_ar_diff"] for r in rows_b])
        L.append(f"\nper-document cos(AR, diff): mean {m:+.3f} [{lo:+.3f}, {hi:+.3f}]; share < 0: "
                 f"{100 * sum(r['cos_ar_diff'] < 0 for r in rows_b) / len(rows_b):.1f}%")
        if sums:
            c = lambda a, b: float(F.cosine_similarity(sums[a][None], sums[b][None]).item())
            L.append(f"cosine of the gradients summed over the documents: AR-diff {c('ar', 'diff'):+.3f}, "
                     f"AR-plan {c('ar', 'plan'):+.3f}, plan-diff {c('plan', 'diff'):+.3f}")
    text = "\n".join(L) + "\n"
    open(os.path.join(out, "PROBE.md"), "w").write(text)
    print(text)


def save_csv(rows, path):
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


# ----------------------------------------------------------------------------- main
def main():
    import hyre_common as hc

    def extra(p):
        p.add_argument("--out", required=True)
        p.add_argument("--parts", default="A,B")
        p.add_argument("--b_docs", type=int, default=0, help="documents for B (0 = same as A)")
    ours, args = hc.parse_args(extra)
    os.makedirs(ours.out, exist_ok=True)
    args, model, D, tok, training_args = hc.load_model(ours, args)
    inner, _, _ = hc.parts(model)
    c = getattr(inner, "v2_cfg", None)
    if not c or c.get("lambda_diff", 0) <= 0:
        raise SystemExit("needs a HyRe checkpoint trained WITH the diffusion loss (lambda_diff > 0)")
    object.__setattr__(inner, "v2_tok", tok)
    for q in inner.parameters():
        q.requires_grad = False
    for q in inner.plan.parameters():
        q.requires_grad = True
    inner.eval()
    th.manual_seed(ours.seed)
    loader = hc.get_dataloader_summ(args, tok, ours.split, 0, False)
    it = iter(loader) if not hasattr(loader, "__next__") else loader
    dev = next(inner.parameters()).device
    parts = set(ours.parts.split(","))
    rows_a, rows_b, sums, n, first = [], [], None, 0, None
    nb = ours.b_docs or ours.max_docs or 400
    while n < (ours.max_docs or 400):
        try:
            b = next(it)
        except StopIteration:
            break
        b = b[0] if isinstance(b, (tuple, list)) else b
        u = hc.doc_uid(b["input_ids"][0], b["attention_mask"][0])
        if first is None:
            first = u
        elif u == first:
            break
        b = {k: b[k].to(dev) for k in ("input_ids", "attention_mask", "decoder_input_ids", "decoder_input_ids2")}
        with th.autocast("cuda", dtype=th.bfloat16):
            if "A" in parts:
                ra = probe_A(inner, D, b, tok)
                for r in ra:
                    r["doc"] = n + r["i"]
                rows_a += ra
            if "B" in parts and n < nb:
                rb, s = probe_B(inner, D, b, tok)
                rows_b += rb
                if s:
                    sums = s if sums is None else {k: sums[k] + s[k] for k in s}
        n += b["input_ids"].size(0)
        print(f"{n} documents", flush=True)
    save_csv(rows_a, os.path.join(ours.out, "probe_A.csv"))
    save_csv(rows_b, os.path.join(ours.out, "probe_B.csv"))
    report(rows_a, rows_b, sums, ours.out, {"ckpt": ours.ckpt, "split": ours.split, "docs": n,
                                            "lambda_reason": c["lambda_reason"], "lambda_diff": c["lambda_diff"]})


if __name__ == "__main__":
    main()
