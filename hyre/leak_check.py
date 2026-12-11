"""
leak_check.py — quantifies target information in the NARP training prefix (Table "tab:leak").

For several timesteps t, builds the training prefix exactly as training_losses() does
    p_t = abar_t * sg(x0_hat(x_t)) + (1 - abar_t) * sg(z_plan),   x_t = q_sample(x0 = emb(summary), t)
and computes the teacher-forced AR loss (nats/token) of the reference summary with
  * matched prefix    : built from the same document
  * mismatched prefix : prefix of another document in the batch (roll by 1)
A large matched-vs-mismatched gap at small t that vanishes as t -> T means the prefix leaks the target.
The last row uses z_plan only (= the inference prefix).

Example:
  python hyre_scripts/leak_check.py --ckpt .../ema.pt --split valid --max_docs 400 --batch_size 8 \
      --out outputs/leak_arxiv.json
"""
import json

import torch as th
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutput

import hyre_common as hc
from hyre_common import get_dataloader_summ


def extra(p):
    p.add_argument("--out", required=True)
    p.add_argument("--t_values", type=int, nargs="+", default=[0, 20, 100, 500, 1000, 1500, 1999])


def _extract(arr, t, shape):
    a = th.as_tensor(arr, device=t.device, dtype=th.float32)[t]
    while a.dim() < len(shape):
        a = a[..., None]
    return a.expand(shape)


@th.no_grad()
def ar_nll(inner, prefix, ids, am, labels_full, pad_id):
    enc = inner.input_transformers.led.encoder(input_ids=ids, attention_mask=am, return_dict=True).last_hidden_state
    h = th.cat([prefix.to(enc.dtype), enc], 1)
    attn = th.cat([th.ones(prefix.shape[:2], device=h.device, dtype=am.dtype), am], 1)
    logits = inner.input_transformers(encoder_outputs=BaseModelOutput(last_hidden_state=h),
                                      decoder_input_ids=labels_full[:, :-1], attention_mask=attn,
                                      return_dict=True).logits
    tgt = labels_full[:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1),
                           ignore_index=pad_id, reduction="mean").item()


def main():
    ours, args = hc.parse_args(extra)
    args, model, diffusion, tok, _ = hc.load_model(ours, args)
    inner, _, _ = hc.parts(model)
    pad_id = tok.pad_token_id
    dev = hc.dist_util.dev()
    loader = get_dataloader_summ(args, tok, ours.split, getattr(args, "num_workers", 0), False)
    it = iter(loader) if not hasattr(loader, "__next__") else loader

    res = {f"t={t}": [0.0, 0.0] for t in ours.t_values}
    res["z_plan only"] = [0.0, 0.0]
    n_b, seen = 0, 0
    warned = False
    while seen < (ours.max_docs or 400):
        batch = next(it)
        if isinstance(batch, (tuple, list)):
            batch = batch[0]
        ids, am = batch["input_ids"].to(dev), batch["attention_mask"].to(dev)
        ids2 = batch["decoder_input_ids2"].to(dev)
        if "decoder_input_ids" in batch:
            ids_diff = batch["decoder_input_ids"].to(dev)
        else:
            L = getattr(inner, "prefix_length", None) or args.sequence_len
            ids_diff = ids2[:, :L]
            if not warned:
                hc.logger.log("[warn] loader has no decoder_input_ids; using the first L_p reference tokens as x0")
                warned = True
        B = ids.size(0)
        if B < 2:
            continue
        mk = {"input_ids": ids, "attention_mask": am}

        x0 = inner.get_embeds(ids_diff)
        x0 = x0 * (5.0 / x0.norm(dim=-1, keepdim=True).clamp(min=5.0))   # same clipping as training
        for tv in ours.t_values:
            t = th.full((B,), tv, device=dev, dtype=th.long)
            x_t = diffusion.q_sample(x0, t, noise=th.randn_like(x0))
            out, z = hc._call_model(model, x_t, diffusion._scale_timesteps(t), dict(mk))
            x0_hat = diffusion.x0_helper(out, x_t, t)["pred_xstart"]
            a = _extract(diffusion.alphas_cumprod, t, z.shape)
            p = a * x0_hat + (1 - a) * z
            res[f"t={tv}"][0] += ar_nll(inner, p, ids, am, ids2, pad_id)
            res[f"t={tv}"][1] += ar_nll(inner, th.roll(p, 1, 0), ids, am, ids2, pad_id)
        z = hc.zplan_single_pass(model, diffusion, mk, B, x0.size(1), x0.size(2))
        res["z_plan only"][0] += ar_nll(inner, z, ids, am, ids2, pad_id)
        res["z_plan only"][1] += ar_nll(inner, th.roll(z, 1, 0), ids, am, ids2, pad_id)
        n_b += 1; seen += B
        hc.logger.log(f"{seen} docs")

    table = {k: {"matched": round(v[0] / n_b, 4), "mismatched": round(v[1] / n_b, 4),
                 "gap": round((v[1] - v[0]) / n_b, 4)} for k, v in res.items()}
    table["_n_docs"] = seen
    json.dump(table, open(ours.out, "w"), indent=2)
    print(f"{'prefix':<14}{'matched':>10}{'mismatched':>12}{'gap':>8}")
    for k, v in table.items():
        if not k.startswith("_"):
            print(f"{k:<14}{v['matched']:>10.3f}{v['mismatched']:>12.3f}{v['gap']:>8.3f}")
    print("\nLaTeX rows:")
    for k, v in table.items():
        if not k.startswith("_"):
            print(f"{k.replace('t=', '')} & {v['matched']:.3f} & {v['mismatched']:.3f} \\\\")


if __name__ == "__main__":
    main()
