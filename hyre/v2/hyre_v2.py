"""
hyre_v2.py — HyRe-DDPM v2: what changes with respect to the submitted model, and why.

Problems found in the original training code (main_fast.py / trainer_fast.py / gaussian_diffusion_mem.py /
transformer_model_long_mem.py), each fixed here:

 1. The LED decoder is ALSO the diffusion denoiser (forward() runs input_transformers on x_t and returns its
    last hidden state as the epsilon prediction), so the epsilon-MSE loss rewrites the summarisation decoder.
    -> v2: the decoder is frozen (default) or only receives gradients from the AR loss; the denoiser is the
       frozen decoder plus small trainable input/output heads.
 2. The prefix is detached (z_plan.detach()), so the AR loss never trains the memory / planning modules: z_plan
    only learns to regress the mean embedding of the first 32 summary tokens, and the decoder ignores it
    (test: prefix vs no prefix = +0.4 R-1 / -0.2 R-2).
    -> v2: the prefix is trained end-to-end by the AR loss (it depends on the source only: no target leak).
 3. NARP mixes the target into the training prefix (abar_t * x0_hat), but inference uses z_plan only.
    -> v2: training prefix = inference prefix.
 4. z_plan is ONE vector (Linear of two mean-pooled vectors) repeated 32 times.
    -> v2: PlanResampler: 32 learned queries cross-attend to the retrieved chunks (token level) and to the
       chunk memory, 2 layers, so the 32 prefix vectors can carry different content.
 5. HopfieldTopMemory computes top-k scores under no_grad, so its q/k projections never receive gradients
    (retrieval stays at its random initialisation).
    -> v2: retrieval scores enter the attention as a log-weight bias, so the scorer is trained.
 6. trainer_fast._anneal_lr() overwrites the lr of EVERY param group with the base lr (1e-4), so the decoder
    was trained at 1e-4 instead of the intended 1e-5 (and embeddings at 1e-4 instead of 5e-6).
    -> v2: the schedule multiplies each group's own base lr.
 7. EMA 0.9999 is updated once per optimizer step; 20K micro-steps / accum 8 = 2.5K updates, so the EMA
    checkpoint still holds 0.9999^2500 = 78 % of the initial weights (random for the new modules).
    -> v2: EMA with warm-up decay min(rate, (1+n)/(10+n)); raw weights are saved as well.
 8. The decoder was trained with decoder input [<s>, x1, ...] -> labels [x1, ...], while LED (and generate())
    use decoder input [</s>, <s>, x1, ...] -> labels [<s>, x1, ..., </s>].   -> v2: the LED convention.
 9. The encoder states used by HyRe have no global attention, the LED initialisation was fine-tuned WITH
    global attention on the first token.   -> v2: global attention on <s> (configurable).
10. The project's LED class encodes 16K tokens ~50x slower than Hugging Face LED (same weights).
    -> v2: Hugging Face LEDForConditionalGeneration (weights copied, checked equal at load).
"""
import math
import re
import types

import torch as th
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutput

V2_DEFAULTS = dict(
    n_queries=32, plan_layers=2, plan_heads=16, top_k=8, chunk_size=512, plan_dropout=0.1,
    dec_mode="frozen",          # frozen | xattn (decoder cross-attention trainable) | full
    prefix="plan",              # plan | none | static | gated
                                #   gated  = the prefix is NOT concatenated to the source states: every decoder
                                #            layer gets an extra cross-attention over the prefix, added as
                                #            tanh(alpha_l) * attn(LN(h), prefix) with alpha_l = 0 at start
                                #            (Flamingo-style). At initialisation the model IS the LED; the source
                                #            cross-attention is never perturbed by prefix keys
                                #   none   = matched control without prefix
                                #   static = learned prefix of the same length and the same modules/parameters,
                                #            but input-independent (no retrieval, no source states): R4 control (b)
    lambda_reason=0.1,          # weight of the plan -> x0 regression (x100 inside as in the original; 0.1 keeps the AR gradient dominant under clipping)
    lambda_diff=0.1,            # weight of the auxiliary denoising loss (0 = no diffusion: ablation)
    global_attn=True, hf_led=True, label_smoothing=0.0,
    primer_path="",             # LED initialisation folder: Hugging Face LED is loaded from it directly
    repack=True,                # encode only the real tokens (attention_mask > 0, id < vocab), left-aligned, as
                                #     LED is used with generate(); the project's loader pads to 16K and the
                                #     padded encoding differs (diag_paths.py). False = behaviour of runs before this fix
    clean_targets=False,        # remove <S>, </S>, <sent-sep> from the TRAINING summaries (PubMed/arXiv abstract_text
                                #     keeps <S> ... </S> in every sentence; dataloading_mem_infer.py removes only
                                #     <sent-sep>), by decode -> regex -> re-encode with the LED tokenizer
    gate_init=0.0,              # gated prefix: initial alpha (tanh(0) = 0 -> starts as the LED)
    direct_len=0,               # >0: the decoder cross-attends only to the first direct_len source tokens
                                #     (+ prefix); the memory/plan still sees the whole (16K) encoded source
    # --- prefix="latent" (experiment E): STOCHASTIC plan with a diffusion prior ---------------------------------
    #   training : a posterior reads the source plan AND the reference summary and outputs a normalised latent
    #              (latent_dim per plan vector); the prefix = heads(source plan + from_lat(latent + noise)); a small
    #              diffusion prior learns p(latent | source plan) (epsilon loss, own cosine schedule)
    #   inference: the latent is SAMPLED from the prior (DDIM, latent_sample_steps) -> different samples give
    #              different plans. HYRE_LATENT_INFER=zero uses latent 0, HYRE_LATENT_SEED sets the sampling seed
    latent_dim=32, latent_noise=0.2, latent_T=1000, latent_sample_steps=50, lambda_prior=1.0,
    latent_prior_grad=False,    # True = the prior loss also shapes the posterior (risk: latent collapses to a constant)
    latent_eval="prior",        # teacher-forced evaluation (trainer): prior | posterior | zero
    latent_init="zero",         # from_lat initialisation: zero (start exactly at HyRe) | small (std 0.02, latent used from step 0)
    latent_lr_mult=1.0,         # learning-rate multiplier of the latent modules (posterior, from_lat, prior)
    read="hybrid",              # what the plan queries attend to (ablation of the hybrid read):
                                #   hybrid = chunk memory (all chunks) + token states of the top-k chunks (paper)
                                #   memory = chunk memory only (no top-k; the retrieval projections are unused)
                                #   tokens = token states of the top-k chunks only (weights as attention bias)
)


# ----------------------------------------------------------------------------- modules
class GatedPrefixAttn(nn.Module):
    """Wraps a decoder layer's cross-attention (kept as .orig, unchanged) and adds a gated attention over the
    prefix stored in the shared dict `holder` ("prefix": [B, Lp, d] or None = off). Output of the original
    module + tanh(alpha) * attn(LN(h), prefix); alpha starts at gate_init (0 -> identical to the original)."""

    def __init__(self, orig, d, h, drop, holder, gate_init=0.0):
        super().__init__()
        self.orig = orig
        self.ln = nn.LayerNorm(d)
        self.attn = _Attn(d, h, drop)
        self.alpha = nn.Parameter(th.full((1,), float(gate_init)))
        object.__setattr__(self, "holder", holder)          # plain dict, not a submodule

    def forward(self, *args, **kw):
        out = self.orig(*args, **kw)
        p = self.holder.get("prefix")
        if p is None:
            return out
        h = kw["hidden_states"] if "hidden_states" in kw else args[0]
        if p.size(0) != h.size(0):                            # beam search expands the batch (repeat_interleave)
            p = p.repeat_interleave(h.size(0) // p.size(0), 0)
        extra = self.attn(self.ln(h), p.to(h.dtype))
        y = out[0] + th.tanh(self.alpha).to(h.dtype) * extra
        return (y,) + tuple(out[1:]) if isinstance(out, tuple) else y



class _Attn(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.h, self.dh, self.drop = h, d // h, drop
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, kv, bias=None):
        B, Lq, D = x.shape
        Lk = kv.size(1)
        q = self.q(x).view(B, Lq, self.h, self.dh).transpose(1, 2)
        k = self.k(kv).view(B, Lk, self.h, self.dh).transpose(1, 2)
        v = self.v(kv).view(B, Lk, self.h, self.dh).transpose(1, 2)
        if bias is not None:
            bias = bias.to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.drop if self.training else 0.0)
        return self.o(out.transpose(1, 2).reshape(B, Lq, D))


class _Block(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.xattn, self.sattn = _Attn(d, h, drop), _Attn(d, h, drop)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, kv, bias):
        x = x + self.drop(self.xattn(self.ln1(x), kv, bias))
        y = self.ln2(x)
        x = x + self.drop(self.sattn(y, y))
        return x + self.drop(self.ffn(self.ln3(x)))


class PlanResampler(nn.Module):
    """Source-only plan: trainable top-k chunk retrieval + learned queries over the retrieved tokens."""

    def __init__(self, d, n_queries=32, n_layers=2, n_heads=16, top_k=8, chunk_size=512, dropout=0.1, read="hybrid"):
        super().__init__()
        if read not in ("hybrid", "memory", "tokens"):
            raise ValueError(f"read must be hybrid | memory | tokens, got {read}")
        self.top_k, self.cs, self.read = top_k, chunk_size, read
        self.queries = nn.Parameter(th.randn(n_queries, d) * 0.02)
        self.doc_proj = nn.Linear(d, d)
        self.wq, self.wk = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.blocks = nn.ModuleList(_Block(d, n_heads, dropout) for _ in range(n_layers))
        self.ln_out = nn.LayerNorm(d)
        self.to_emb = nn.Linear(d, d)        # plan in the token-embedding space (regressed on x0)
        self.to_prefix = nn.Linear(d, d)     # prefix in the encoder-output space (read by cross-attention)
        self.prefix_ln = nn.LayerNorm(d)     # initialised from the encoder's last LayerNorm (attach_v2)

    def retrieve(self, enc, am):
        B, L, D = enc.shape
        cs = self.cs
        M = (L + cs - 1) // cs
        pad = M * cs - L
        if pad:
            enc = th.cat([enc, enc.new_zeros(B, pad, D)], 1)
            am = th.cat([am, am.new_zeros(B, pad)], 1)
        ch = enc.view(B, M, cs, D)
        cm = am.view(B, M, cs).to(enc.dtype)
        mem = (ch * cm[..., None]).sum(2) / cm.sum(2).clamp(min=1)[..., None]          # [B, M, D]
        valid = cm.sum(2) > 0                                                             # [B, M]
        amf = am.to(enc.dtype)
        qd = (enc * amf[..., None]).sum(1) / amf.sum(1).clamp(min=1)[:, None]             # [B, D]
        s = (self.wq(qd)[:, None, :] * self.wk(mem)).sum(-1) / math.sqrt(D)               # [B, M], trainable
        s = s.float().masked_fill(~valid, -1e4)
        k = min(self.top_k, M)
        vals, idx = s.topk(k, dim=-1)                                                     # gradient flows via vals
        logw = F.log_softmax(vals, dim=-1)                                                # [B, k]
        tok = th.gather(ch, 1, idx[:, :, None, None].expand(B, k, cs, D)).reshape(B, k * cs, D)
        tm = th.gather(cm, 1, idx[:, :, None].expand(B, k, cs)).reshape(B, k * cs) > 0
        tok_bias = logw[:, :, None].expand(B, k, cs).reshape(B, k * cs).masked_fill(~tm, float("-inf"))
        mem_bias = th.zeros_like(s).masked_fill(~valid, float("-inf"))
        if self.read == "memory":
            kv, bias = mem, mem_bias
        elif self.read == "tokens":
            kv, bias = tok, tok_bias
        else:
            kv = th.cat([mem, tok], 1)
            bias = th.cat([mem_bias, tok_bias], 1)
        return kv, bias[:, None, None, :], qd, idx                                       # bias [B, 1, 1, Lkv]

    def forward_static(self, B):
        """Same queries, blocks and heads, but no source: every block cross-attends to the queries themselves."""
        x = self.queries[None].expand(B, -1, -1)
        for blk in self.blocks:
            x = blk(x, x, None)
        z = self.ln_out(x)
        return self.prefix_ln(self.to_prefix(z)), self.to_emb(z), None

    def plan_states(self, enc, am):
        """Source-only plan states [B, Lp, d] (before the two output heads) and the retrieved chunk ids."""
        kv, bias, qd, idx = self.retrieve(enc, am)
        x = self.queries[None].expand(enc.size(0), -1, -1) + self.doc_proj(qd)[:, None]
        for blk in self.blocks:
            x = blk(x, kv, bias)
        return self.ln_out(x), idx

    def heads(self, z):
        return self.prefix_ln(self.to_prefix(z)), self.to_emb(z)

    def forward(self, enc, am):
        z, idx = self.plan_states(enc, am)
        p, e = self.heads(z)
        return p, e, idx


def _sinusoid(t, dim):
    half = dim // 2
    f = th.exp(-math.log(10000.0) * th.arange(half, device=t.device, dtype=th.float32) / half)
    a = t.float()[:, None] * f[None]
    return th.cat([th.cos(a), th.sin(a)], -1)


class LatentPlan(nn.Module):
    """Experiment E: a stochastic plan. posterior(source plan, reference) -> latent [B, Lp, r] (layer-normalised,
    so its marginal scale matches N(0, I)); prior = epsilon-prediction diffusion over the latent conditioned on the
    source plan; sample() = DDIM (eta 0) from N(0, I). from_lat is zero-initialised: at the start the model IS the
    deterministic plan."""

    def __init__(self, d, r, n_heads, drop, T=1000, prior_layers=2):
        super().__init__()
        self.d, self.r, self.T = d, r, T
        self.post = _Block(d, n_heads, drop)
        self.to_lat = nn.Linear(d, r)
        self.from_lat = nn.Linear(r, d)
        nn.init.zeros_(self.from_lat.weight); nn.init.zeros_(self.from_lat.bias)
        self.prior_in = nn.Linear(r, d)
        self.t_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.prior = nn.ModuleList(_Block(d, n_heads, drop) for _ in range(prior_layers))
        self.prior_ln = nn.LayerNorm(d)
        self.prior_out = nn.Linear(d, r)
        s = 0.008                                                   # cosine schedule (Nichol & Dhariwal)
        x = th.linspace(0, T, T + 1, dtype=th.float64)
        f = th.cos(((x / T) + s) / (1 + s) * math.pi / 2) ** 2
        abar = (f / f[0])[1:].clamp(min=1e-5, max=0.99999)
        self.register_buffer("abar", abar.float(), persistent=False)

    def posterior(self, zsrc, ref, ref_mask):
        bias = th.zeros(ref_mask.shape, device=ref.device, dtype=th.float32).masked_fill(ref_mask == 0, float("-inf"))
        h = self.post(zsrc, ref.to(zsrc.dtype), bias[:, None, None, :])
        return F.layer_norm(self.to_lat(h).float(), (self.r,))

    def eps(self, zt, t, zsrc):
        x = self.prior_in(zt.to(zsrc.dtype)) + self.t_mlp(_sinusoid(t, self.d).to(zsrc.dtype))[:, None]
        for blk in self.prior:
            x = blk(x, zsrc, None)
        return self.prior_out(self.prior_ln(x)).float()

    def prior_loss(self, z0, zsrc):
        t = th.randint(0, self.T, (z0.size(0),), device=z0.device)
        e = th.randn_like(z0)
        ab = self.abar[t].view(-1, 1, 1)
        zt = ab.sqrt() * z0 + (1 - ab).sqrt() * e
        return ((self.eps(zt, t, zsrc) - e) ** 2).mean()

    @th.no_grad()
    def sample(self, zsrc, steps=50, generator=None):
        B, L = zsrc.shape[:2]
        z = th.randn((B, L, self.r), device=zsrc.device, generator=generator, dtype=th.float32)
        ts = th.linspace(self.T - 1, 0, steps, device=zsrc.device).round().long()
        for i, t in enumerate(ts):
            ab = self.abar[t]
            ab_prev = self.abar[ts[i + 1]] if i + 1 < len(ts) else th.tensor(1.0, device=z.device)
            e = self.eps(z, t.expand(B), zsrc)
            x0 = (z - (1 - ab).sqrt() * e) / ab.sqrt()
            x0 = F.layer_norm(x0, (self.r,)).clamp(-4, 4)          # posterior latents are layer-normalised
            e = (z - ab.sqrt() * x0) / (1 - ab).sqrt().clamp(min=1e-4)
            z = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * e
        return F.layer_norm(z, (self.r,))


# ----------------------------------------------------------------------------- model surgery
def to_hf_led(src):
    """Hugging Face LEDForConditionalGeneration with the weights of the project's LED (same state-dict keys)."""
    from transformers import LEDConfig, LEDForConditionalGeneration
    cfg = LEDConfig.from_dict(src.config.to_dict())
    cfg.use_cache = True
    hf = LEDForConditionalGeneration(cfg)
    missing, unexpected = hf.load_state_dict(src.state_dict(), strict=False)
    bad = [k for k in missing if not k.endswith(("final_logits_bias", "embed_tokens.weight", "lm_head.weight"))]
    if bad:
        raise RuntimeError(f"Hugging Face LED does not match the project's LED; missing {bad[:5]}")
    hf.tie_weights()
    return hf


def load_hf_led(path):
    from transformers import LEDForConditionalGeneration
    hf, info = LEDForConditionalGeneration.from_pretrained(path, output_loading_info=True)
    bad = [k for k in info.get("missing_keys", [])
           if not k.endswith(("final_logits_bias", "embed_tokens.weight", "lm_head.weight"))]
    if bad:
        raise RuntimeError(f"LED initialisation {path}: missing weights {bad[:5]}")
    hf.config.use_cache = True
    return hf


def check_same_weights(project_led, hf):
    """Reports whether the project's LED class loaded the same weights (informational)."""
    try:
        a = project_led.led.shared.weight.detach().float().cpu()
        b = hf.led.shared.weight.detach().float().cpu()
        diff = float((a - b).abs().max()) if a.shape == b.shape else float("inf")
    except Exception as e:                                    # noqa: BLE001
        print(f"[v2] could not compare project LED and HF LED weights: {e}")
        return
    if diff > 1e-4:
        print(f"[v2] WARNING: the project's LED class did NOT load the initialisation correctly in this "
              f"transformers version (max |diff| of embeddings = {diff:.3g}); using the Hugging Face weights")
    else:
        print("[v2] project LED and Hugging Face LED weights are identical")


def attach_v2(inner, cfg):
    """Adds the v2 modules to a TransformerNetModel_encoder_decoder (in place). Call BEFORE load_state_dict."""
    c = dict(V2_DEFAULTS); c.update(cfg or {})
    if cfg and "repack" not in cfg:          # checkpoints trained before the repack fix keep their behaviour
        c["repack"] = False
    if cfg and "clean_targets" not in cfg:
        c["clean_targets"] = False
    inner.v2_cfg = c
    if c["hf_led"] and type(inner.input_transformers).__module__.split(".")[0] != "transformers":
        if c.get("primer_path"):
            # Load the LED initialisation with Hugging Face directly. The project's LED class (written for
            # transformers 4.2x) can silently fail to load the checkpoint under newer transformers (random
            # weights, loss ~ ln|V| = 10.8), so it is not trusted as the source of the weights.
            hf = load_hf_led(c["primer_path"])
            check_same_weights(inner.input_transformers, hf)
        else:
            hf = to_hf_led(inner.input_transformers)
        inner.input_transformers = hf
        if hasattr(inner, "lm_head"):
            inner.lm_head.weight = inner.input_transformers.led.shared.weight
    d = inner.input_transformers.config.d_model
    inner.plan = PlanResampler(d, c["n_queries"], c["plan_layers"], c["plan_heads"], c["top_k"], c["chunk_size"],
                               c["plan_dropout"], c.get("read", "hybrid"))
    enc_layers = inner.input_transformers.led.encoder.layers
    last_ln = getattr(enc_layers[-1], "final_layer_norm", None)
    if last_ln is not None:
        inner.plan.prefix_ln.load_state_dict(last_ln.state_dict())
    if c["prefix"] == "latent":
        inner.latent = LatentPlan(d, c["latent_dim"], c["plan_heads"], c["plan_dropout"], c["latent_T"])
        if c.get("latent_init", "zero") == "small":
            nn.init.normal_(inner.latent.from_lat.weight, std=0.02)
    inner.v2_zcond = nn.Linear(d, d)
    nn.init.zeros_(inner.v2_zcond.weight); nn.init.zeros_(inner.v2_zcond.bias)
    inner.v2_eps_head = nn.Linear(d, d)
    inner.prefix_length = c["n_queries"]
    inner.compute_prefix = types.MethodType(_compute_prefix, inner)
    if c["prefix"] == "gated":
        holder = {"prefix": None}
        wrappers = []
        for layer in inner.input_transformers.led.decoder.layers:
            if not isinstance(layer.encoder_attn, GatedPrefixAttn):
                layer.encoder_attn = GatedPrefixAttn(layer.encoder_attn, d, c["plan_heads"], c["plan_dropout"], holder,
                                                     c.get("gate_init", 0.0))
            wrappers.append(layer.encoder_attn)
        object.__setattr__(inner, "v2_gated", wrappers)
        inner.input_transformers.hyre_gate_holder = holder   # read by hyre_common.generate_from_enc
    inner.encode_v2 = types.MethodType(_encode, inner)
    return inner


def repack(input_ids, attention_mask, vocab_size, pad_id):
    """Keeps the real tokens of every row (attention_mask > 0 and id < vocab), left-aligned, padded to the
    longest row -- the input LED receives in generate() / infer_led.py."""
    keep = (attention_mask > 0) & (input_ids < vocab_size)
    n = keep.sum(1)
    L = max(int(n.max()), 1)
    ids = input_ids.new_full((input_ids.size(0), L), pad_id)
    am = attention_mask.new_zeros((input_ids.size(0), L))
    for i in range(input_ids.size(0)):
        r = input_ids[i][keep[i]]
        ids[i, : r.numel()] = r
        am[i, : r.numel()] = 1
    return ids, am


def _encode(inner, input_ids, attention_mask):
    led = inner.input_transformers
    g = None
    if inner.v2_cfg["global_attn"]:
        g = th.zeros_like(input_ids); g[:, 0] = 1
    enc_mod = led.get_encoder()
    was = enc_mod.training
    enc_mod.eval()                                  # frozen: no dropout, deterministic states
    # LED's sliding-window attention calls tril() on the score dtype; older torch has no bf16 tril on CUDA,
    # so the frozen encoder runs outside autocast (fp32 weights + TF32 matmuls)
    dev_type = input_ids.device.type
    with th.no_grad(), th.autocast(dev_type, enabled=False):
        h = enc_mod(input_ids=input_ids, attention_mask=attention_mask, global_attention_mask=g,
                    return_dict=True).last_hidden_state
    enc_mod.train(was)
    return h


def _compute_prefix(inner, enc, attention_mask):
    """Returns (prefix [B, Lp, d] for the decoder, z_emb [B, Lp, d] in embedding space, retrieved chunk ids)."""
    if inner.v2_cfg.get("prefix") == "static":
        return inner.plan.forward_static(enc.size(0))
    if inner.v2_cfg.get("prefix") == "latent":
        import os
        zsrc, idx = inner.plan.plan_states(enc, attention_mask)
        mode = os.environ.get("HYRE_LATENT_INFER", "prior")
        ref = None
        if mode == "posterior":                                  # oracle: latent from the reference summary
            r_ids = getattr(inner, "_latent_ref", None)
            if r_ids is None:
                raise RuntimeError("HYRE_LATENT_INFER=posterior needs the reference ids in inner._latent_ref")
            pad = inner.input_transformers.config.pad_token_id
            r_ids = r_ids.to(enc.device)
            r_am = (r_ids != pad).long()
            ref = (inner.encode_v2(r_ids, r_am), r_am)
        lat = _latent_for(inner, zsrc, mode, ref)
        p, e = inner.plan.heads(zsrc + inner.latent.from_lat(lat.to(zsrc.dtype)))
        return p, e, idx
    return inner.plan(enc, attention_mask)


def _latent_for(inner, zsrc, mode, ref=None):
    """Latent for the plan: prior sample (inference), zero, or posterior (needs ref = (states, mask))."""
    c = inner.v2_cfg
    if mode == "zero":
        return zsrc.new_zeros(zsrc.shape[:2] + (c["latent_dim"],), dtype=th.float32)
    if mode == "posterior":
        return inner.latent.posterior(zsrc, *ref)
    gen = getattr(inner, "_latent_gen", None)
    if gen is None or gen.device != zsrc.device:
        import os
        gen = th.Generator(device=zsrc.device); gen.manual_seed(int(os.environ.get("HYRE_LATENT_SEED", "0")))
        object.__setattr__(inner, "_latent_gen", gen)
    return inner.latent.sample(zsrc.float(), c["latent_sample_steps"], gen)


def configure_trainable(inner, dec_mode):
    for p in inner.parameters():
        p.requires_grad = False
    new = [inner.plan, inner.v2_zcond, inner.v2_eps_head, inner.input_up_proj_dec, inner.time_embed, inner.LayerNorm]
    if hasattr(inner, "latent"):
        new.append(inner.latent)
    for m in new:
        for p in m.parameters():
            p.requires_grad = True
    dec = inner.input_transformers.led.decoder
    dec_params = []
    if dec_mode == "xattn":
        for layer in dec.layers:
            for m in (layer.encoder_attn, layer.encoder_attn_layer_norm):
                for p in m.parameters():
                    p.requires_grad = True; dec_params.append(p)
    elif dec_mode == "full":
        for n, p in dec.named_parameters():
            if "embed_tokens" in n or "embed_positions" in n:
                continue
            p.requires_grad = True; dec_params.append(p)
    elif dec_mode != "frozen":
        raise ValueError(dec_mode)
    for w in getattr(inner, "v2_gated", []):                # the new gated cross-attentions are new modules
        for m in (w.ln, w.attn):
            for p in m.parameters():
                p.requires_grad = True
        w.alpha.requires_grad = True
    dec_ids = {id(p) for p in dec_params}
    new_params = [p for p in inner.parameters() if p.requires_grad and id(p) not in dec_ids]
    return new_params, dec_params


# ----------------------------------------------------------------------------- losses
_TAGS = re.compile(r"<\s*/?\s*S\s*>|<\s*sent-sep\s*>")


def clean_target_ids(tok, ids, pad_id):
    """Re-tokenise target rows without the sentence tags; same width, padded with pad_id."""
    texts = [" ".join(_TAGS.sub(" ", t).split()) for t in tok.batch_decode(ids.tolist(), skip_special_tokens=True)]
    enc = tok(texts, add_special_tokens=True, truncation=True, max_length=ids.size(1))["input_ids"]
    out = ids.new_full(ids.shape, pad_id)
    for i, e in enumerate(enc):
        out[i, : len(e)] = th.tensor(e, dtype=ids.dtype)
    return out


def shift_right(labels, pad_id, start_id):
    x = labels.new_full(labels.shape, pad_id)
    x[:, 1:] = labels[:, :-1]
    x[:, 0] = start_id
    x.masked_fill_(x == -100, pad_id)
    return x


def training_losses_v2(diffusion, inner, batch, t, ar_only=False):
    """
    batch: input_ids, attention_mask (source), decoder_input_ids (first tokens of the summary, for the plan
    regression / denoising target, length = sequence_len), decoder_input_ids2 (<s> summary </s>, padded).
    Returns dict of per-batch scalar losses; "aux" and "ar" are kept apart for the gradient routing.
    """
    c = inner.v2_cfg
    led = inner.input_transformers
    pad = led.config.pad_token_id
    ids, am = batch["input_ids"], batch["attention_mask"]
    if c.get("clean_targets"):
        tok = getattr(inner, "v2_tok", None)
        if tok is None:
            raise RuntimeError("clean_targets needs the tokenizer: main_v2.py sets inner.v2_tok")
        batch = dict(batch)
        for k in ("decoder_input_ids2", "decoder_input_ids"):
            batch[k] = clean_target_ids(tok, batch[k], pad)
    if c.get("repack"):
        ids, am = repack(ids, am, led.config.vocab_size, pad)
    enc = inner.encode_v2(ids, am)
    loss_prior = None
    if c["prefix"] == "latent":
        zsrc, _ = inner.plan.plan_states(enc, am)
        mode = c.get("latent_eval", "prior") if ar_only else "posterior"
        ref = None
        if mode == "posterior" or not ar_only:
            r_ids = batch["decoder_input_ids2"]
            r_am = (r_ids != pad).long()
            ref = (inner.encode_v2(r_ids, r_am), r_am)              # frozen encoder on the reference summary
        lat = _latent_for(inner, zsrc, mode, ref)
        if not ar_only:
            z0 = lat
            lat = lat + c["latent_noise"] * th.randn_like(lat)      # information bottleneck
            loss_prior = inner.latent.prior_loss(z0 if c.get("latent_prior_grad", False) else z0.detach(), zsrc)
        prefix, z_emb = inner.plan.heads(zsrc + inner.latent.from_lat(lat.to(zsrc.dtype)))
    else:
        prefix, z_emb, _ = inner.compute_prefix(enc, am)       # memory/plan: whole encoded source
    if c.get("direct_len", 0) > 0:                           # decoder: first direct_len tokens only
        enc, am = enc[:, : c["direct_len"]], am[:, : c["direct_len"]]
    holder = getattr(led, "hyre_gate_holder", None)
    if holder is not None:                                  # gated: prefix read by the gated attentions only
        holder["prefix"] = None if c["prefix"] == "none" else prefix
    if c["prefix"] == "none" or holder is not None:
        enc_aug, attn = enc, am
    else:
        enc_aug = th.cat([prefix.to(enc.dtype), enc], 1)
        attn = th.cat([am.new_ones(prefix.shape[:2]), am], 1)

    # 1) AR loss, LED convention: decoder input = shift_right(<s> y </s>), labels = <s> y </s>
    labels = batch["decoder_input_ids2"].clone()
    labels[labels == pad] = -100
    dec_in = shift_right(labels, pad, led.config.decoder_start_token_id)
    out = led(encoder_outputs=BaseModelOutput(last_hidden_state=enc_aug), attention_mask=attn,
              decoder_input_ids=dec_in, use_cache=False, return_dict=True)
    loss_ar = F.cross_entropy(out.logits.float().view(-1, out.logits.size(-1)), labels.view(-1),
                              ignore_index=-100, label_smoothing=c["label_smoothing"])
    terms = {"loss_ar": loss_ar}
    if c["prefix"] == "none" or ar_only:
        terms["ar"], terms["aux"] = loss_ar, None
        return terms

    # 2) plan regression on the embeddings of the first summary tokens (as the original reasoning loss)
    tgt = batch["decoder_input_ids"]
    with th.no_grad():
        x0 = inner.get_embeds(tgt).float()
        x0 = x0 * (5.0 / x0.norm(dim=-1, keepdim=True).clamp(min=5.0))
        # the project's schedule can be per token ([T, token_max_length]) or global ([T])
        std0 = th.as_tensor(diffusion.sqrt_one_minus_alphas_cumprod[0], dtype=x0.dtype, device=x0.device)
        std0 = std0.reshape(1, -1, 1)[:, : x0.size(1)] if std0.dim() > 0 and std0.numel() > 1 else std0.reshape(())
        x_start = x0 + std0 * th.randn_like(x0)
    Lp = min(z_emb.size(1), x_start.size(1))
    x_start_full = x_start                 # the project's schedule can be per token: noise at full length, then cut
    tgt, x_start, z_emb = tgt[:, :Lp], x_start[:, :Lp], z_emb[:, :Lp]
    m = (tgt != pad).float()
    se = ((z_emb.float() - x_start) ** 2).mean(-1)
    loss_reason = 100.0 * (se * m).sum() / m.sum().clamp(min=1)
    terms["loss_reason"] = loss_reason
    aux = c["lambda_reason"] * loss_reason
    if loss_prior is not None:
        terms["loss_prior"] = loss_prior
        aux = aux + c["lambda_prior"] * loss_prior

    # 3) auxiliary denoising loss: epsilon prediction for x_t, conditioned on the plan (z_emb) and on the
    #    decoder's cross-attention over [prefix; source]; the decoder weights are not updated by this loss
    if c["lambda_diff"] > 0:
        from src.modeling.diffusion.nn import timestep_embedding
        noise = th.randn_like(x_start_full)
        x_t = diffusion.q_sample(x_start_full, t, noise=noise)[:, :Lp]    # identical to before when Lp = full length
        noise = noise[:, :Lp]
        temb = inner.time_embed(timestep_embedding(t, inner.in_channels))
        h_in = inner.input_up_proj_dec(x_t.to(z_emb.dtype)) + temb[:, None, :] + inner.v2_zcond(z_emb)
        h_in = inner.dropout(inner.LayerNorm(h_in))
        dmask = (tgt != pad).long()
        h = led.led.decoder(inputs_embeds=h_in, attention_mask=dmask, encoder_hidden_states=enc_aug,
                            encoder_attention_mask=attn, use_cache=False, return_dict=True).last_hidden_state
        eps = inner.v2_eps_head(h).float()
        loss_diff = ((eps - noise) ** 2).mean()
        terms["loss_diff"] = loss_diff
        aux = aux + c["lambda_diff"] * loss_diff
    terms["ar"], terms["aux"] = loss_ar, aux
    return terms
