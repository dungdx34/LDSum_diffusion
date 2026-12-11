"""
hyre_common.py — shared helpers for the HyRe-DDPM revision experiments.

The project code (args_utils, model_utils, the dataloader module, src/) is imported from the
directory in $HYRE_REPO (set per dataset by run/_job.sh), or from the current directory.
The dataloader module name can be changed with $HYRE_DATALOADER (default dataloading_mem_infer2).

Everything mirrors inference_main_mem.py so that numbers stay comparable with the paper.
"""
import argparse
import hashlib
import importlib
import json
import os
import sys
import time

_REPO = os.environ.get("HYRE_REPO", os.getcwd())
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
# stand-ins for torch_geometric / blobfile / mpi4py, used only if the real package is missing (appended to sys.path)
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_compat"))

import numpy as np
import torch as th
from transformers import AutoTokenizer, set_seed
from transformers.modeling_outputs import BaseModelOutput

from args_utils import create_argparser, args_to_dict, model_and_diffusion_defaults
from model_utils import create_model_and_diffusion


def _find_dataloader_module():
    """
    Module that defines get_dataloader_summ in the project. Order: $HYRE_DATALOADER if set, then
    dataloading_mem_infer2, then any .py file in the project root that defines get_dataloader_summ
    (preferring names with 'infer' and 'mem', as used by inference_main_mem.py).
    """
    wanted = os.environ.get("HYRE_DATALOADER", "").strip()
    names = [wanted] if wanted else []
    names.append("dataloading_mem_infer2")
    cands = []
    for f in sorted(os.listdir(_REPO)):
        if f.endswith(".py"):
            try:
                if "def get_dataloader_summ" in open(os.path.join(_REPO, f), encoding="utf-8", errors="ignore").read():
                    cands.append(f[:-3])
            except OSError:
                pass
    cands.sort(key=lambda n: (-("infer" in n), -("mem" in n), n))
    for n in names + cands:
        try:
            mod = importlib.import_module(n)
        except ModuleNotFoundError as e:
            if e.name == n:
                continue
            raise
        if hasattr(mod, "get_dataloader_summ"):
            print(f"[hyre] project {_REPO}: dataloader module '{n}' (candidates found: {cands})", flush=True)
            return mod.get_dataloader_summ
    raise ModuleNotFoundError(
        f"no module defining get_dataloader_summ found in {_REPO} (tried {names + cands}). "
        f"Check PROJ in run/config.sh, or set HYRE_DATALOADER=<module name>.")


get_dataloader_summ = _find_dataloader_module()
from src.utils import dist_util, logger
from src.modeling.diffusion.respace import SpacedDiffusion, space_timesteps


# ----------------------------------------------------------------------------- args
def add_common_args(p: argparse.ArgumentParser):
    p.add_argument("--ckpt", required=True, help="checkpoint .pt (model or ema); training_args.json must be in the same folder")
    p.add_argument("--split", default="test", help="split name understood by get_dataloader_summ (test / valid / validation)")
    p.add_argument("--max_docs", type=int, default=0, help="0 = whole split")
    p.add_argument("--stride", type=int, default=1, help="keep every s-th document (deterministic subset)")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_input_len", type=int, default=16384)
    p.add_argument("--seed", type=int, default=10708)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override entries of training_args.json, e.g. a dataset path (applied last)")
    p.add_argument("--diffusion_steps", type=int, default=2000)
    p.add_argument("--global_attn", choices=["auto", "0", "1"], default="auto",
                   help="global attention on <s> when encoding. auto: as the checkpoint was trained "
                        "(v2: its setting; submitted HyRe: 0 = none). The LED initialisation was fine-tuned with 1")
    # decoding: defaults = inference_main_mem.py
    p.add_argument("--gen_max_len", type=int, default=512)
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--no_repeat_ngram_size", type=int, default=4)
    p.add_argument("--repetition_penalty", type=float, default=1.5)
    p.add_argument("--min_length", type=int, default=0)
    p.add_argument("--length_penalty", type=float, default=1.0)
    p.add_argument("--decoding", choices=["hyre", "led_card"], default="hyre",
                   help="hyre = settings of inference_main_mem.py; led_card = settings of the LED PubMed/arXiv "
                        "model card (4 beams, max 512, min 100, length_penalty 2.0, no-repeat 3, no repetition penalty)")
    return p


def apply_decoding_preset(ours):
    if ours.decoding == "led_card":
        ours.num_beams, ours.gen_max_len, ours.min_length = 4, 512, 100
        ours.length_penalty, ours.no_repeat_ngram_size, ours.repetition_penalty = 2.0, 3, 1.0
    return ours


def parse_args(extra_parser_fn=None):
    """Parse our own args; anything unknown is left to the repo's create_argparser()."""
    p = argparse.ArgumentParser()
    add_common_args(p)
    if extra_parser_fn:
        extra_parser_fn(p)
    ours, rest = p.parse_known_args()
    repo_args, _ = create_argparser().parse_known_args(rest)
    return apply_decoding_preset(ours), repo_args


def _remap_paths(d):
    """
    training_args.json stores absolute paths from training time. If storage moved, rewrite them:
    HYRE_PATH_REMAP="OLD_PREFIX=NEW_PREFIX[;OLD2=NEW2]". A path is rewritten only when the old one does not
    exist and the rewritten one does.
    """
    rules = [r.split("=", 1) for r in os.environ.get("HYRE_PATH_REMAP", "").split(";") if "=" in r]
    for k, v in list(d.items()):
        if not isinstance(v, str) or not v.startswith("/"):
            continue
        for old, new in rules:
            if v.startswith(old) and not os.path.exists(v):
                cand = new + v[len(old):]
                if os.path.exists(cand):
                    print(f"[remap] {k}: {v} -> {cand}", flush=True)
                    d[k] = cand
                    break
        else:
            if not os.path.exists(d[k]) and ("/" in d[k][1:]):
                print(f"[warn] training_args['{k}'] = {d[k]} does not exist", flush=True)



def _remap_str(v):
    """Rewrite one path with HYRE_PATH_REMAP (only if the old path is missing and the new one exists)."""
    if not isinstance(v, str) or not v.startswith("/") or os.path.exists(v):
        return v
    for r in os.environ.get("HYRE_PATH_REMAP", "").split(";"):
        if "=" in r:
            old, new = r.split("=", 1)
            if v.startswith(old) and os.path.exists(new + v[len(old):]):
                print(f"[remap] from_pretrained: {v} -> {new + v[len(old):]}", flush=True)
                return new + v[len(old):]
    return v


def _install_hf_remap():
    """
    Paths hard-coded inside the project code (e.g. AutoConfig.from_pretrained('/old/.../led-large...'))
    cannot be fixed through args, so every Hugging Face from_pretrained call remaps its path argument.
    """
    import transformers
    from transformers import PretrainedConfig, PreTrainedModel, AutoConfig, AutoTokenizer
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    targets = [AutoConfig, AutoTokenizer, PretrainedConfig, PreTrainedModel, PreTrainedTokenizerBase]
    try:
        from transformers.models.auto.auto_factory import _BaseAutoModelClass
        targets.append(_BaseAutoModelClass)
    except Exception:
        pass
    for cls in targets:
        for meth in ("from_pretrained", "get_config_dict"):
            if meth not in cls.__dict__:
                continue
            orig = cls.__dict__[meth]
            fn = orig.__func__ if isinstance(orig, (classmethod, staticmethod)) else orig

            def wrapper(*a, __fn=fn, __static=isinstance(orig, staticmethod), **k):
                a = list(a)
                i = 0 if __static else 1
                if len(a) > i:
                    a[i] = _remap_str(a[i])
                if "pretrained_model_name_or_path" in k:
                    k["pretrained_model_name_or_path"] = _remap_str(k["pretrained_model_name_or_path"])
                return __fn(*a, **k)

            setattr(cls, meth, staticmethod(wrapper) if isinstance(orig, staticmethod) else classmethod(wrapper))


if os.environ.get("HYRE_PATH_REMAP"):
    _install_hf_remap()

# ----------------------------------------------------------------------------- model
def load_model(ours, args):
    set_seed(ours.seed)
    th.manual_seed(ours.seed)
    dist_util.setup_dist()
    logger.configure()

    args.model_name_or_path = ours.ckpt
    args.checkpoint_path = os.path.split(ours.ckpt)[0]
    with open(os.path.join(args.checkpoint_path, "training_args.json")) as f:
        training_args = json.load(f)
    _remap_paths(training_args)
    training_args.update({
        "batch_size": ours.batch_size,
        "diffusion_steps": ours.diffusion_steps,
        "model_name_or_path": ours.ckpt,
        "clamp": "no_clamp",
        "top_p": -1,
        "sequence_len_src": ours.max_input_len,
        "max_length_input": ours.max_input_len,
        "generate_by_q": False,
        "generate_by_mix": False,
        "seed": ours.seed,
    })
    for kv in ours.set:
        k, v = kv.split("=", 1)
        old = training_args.get(k)
        training_args[k] = type(old)(v) if isinstance(old, (int, float)) and not isinstance(old, bool) else v
        print(f"[set] {k}: {old!r} -> {training_args[k]!r}")
    args.__dict__.update(training_args)
    # defaults of create_argparser() that are NOT in training_args.json (e.g. config_name) may also hold
    # old absolute paths: remap every string argument, not only those from the json
    _remap_paths(args.__dict__)
    args.sigma_small = True

    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_primer)
    model, diffusion = create_model_and_diffusion(
        pad_tok_id=(tokenizer.pad_token_id if getattr(tokenizer, "pad_token_id", None) is not None
                    else tokenizer.get_vocab()["<pad>"]),
        resume_checkpoint=getattr(args, "resume_checkpoint", ""),
        **args_to_dict(args, model_and_diffusion_defaults().keys()),
    )
    global GLOBAL_ATTN, IS_V2
    v2cfg = training_args.get("hyre_v2")
    IS_V2 = bool(v2cfg)
    sd = dist_util.load_state_dict(ours.ckpt, map_location="cpu")
    if IS_V2:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "v2"))
        import hyre_v2
        hyre_v2.attach_v2(model, v2cfg)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected:
            raise SystemExit(f"v2 checkpoint has keys the model does not know: {unexpected[:5]}")
        trained = set(sd)
        print(f"[v2] loaded {len(trained)} trained tensors; {len(missing)} tensors from the LED initialisation "
              f"({training_args.get('pretrained_primer')})")
    else:
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # keys of the (unused) graph branch exist in old checkpoints but not when torch_geometric is the
        # stand-in from _compat/ (it has no parameters); every other mismatch is still an error
        graph = (".gat.", ".sag_pooling.")
        stub = getattr(sys.modules.get("torch_geometric"), "STUB", False)
        bad_u = [k for k in unexpected if not (stub and any(g in k for g in graph))]
        if missing or bad_u:
            raise SystemExit(f"checkpoint does not match the model: missing {missing[:5]} unexpected {bad_u[:5]}")
        if unexpected:
            print(f"[load] ignored {len(unexpected)} weights of the unused graph branch (torch_geometric stand-in)")
    GLOBAL_ATTN = (bool(v2cfg.get("global_attn", True)) if IS_V2 else False) if ours.global_attn == "auto" \
        else ours.global_attn == "1"
    print(f"[encode] global attention on <s>: {GLOBAL_ATTN}")
    model.to(dist_util.dev())
    model.eval()
    diffusion.rescale_timesteps = True
    return args, model, diffusion, tokenizer, training_args


def report_config(model, training_args, tokenizer):
    """Print the facts the paper needs (backbone, params, schedule, x0/eps, L_p)."""
    inner = model.module if hasattr(model, "module") else model
    led = inner.input_transformers
    n_total = sum(p.numel() for p in inner.parameters())
    n_train = sum(p.numel() for p in inner.parameters() if p.requires_grad)
    n_led = sum(p.numel() for p in led.parameters())
    info = {
        "pretrained_primer": training_args.get("pretrained_primer"),
        "hidden_size_d_model": getattr(led.config, "d_model", None),
        "encoder_layers": getattr(led.config, "encoder_layers", None),
        "decoder_layers": getattr(led.config, "decoder_layers", None),
        "params_total": n_total,
        "params_requires_grad_at_load": n_train,
        "params_led_backbone": n_led,
        "params_non_backbone": n_total - n_led,
        "prefix_length_attr": getattr(inner, "prefix_length", None),
        "tokenizer_vocab": len(tokenizer),
    }
    for k in ["diffusion_steps", "noise_schedule", "predict_xstart", "learn_sigma", "schedule_sampler",
              "sequence_len", "max_length_tgt", "lr", "batch_size", "learning_steps", "lr_anneal_steps",
              "ema_rate", "top_k", "chunk_size", "prefix_len", "use_cfg", "p_drop", "cfg_drop_prob"]:
        if k in training_args:
            info["train." + k] = training_args[k]
    return info


def spaced(diffusion, steps):
    sd = SpacedDiffusion(
        use_timesteps=space_timesteps(diffusion.num_timesteps, str(steps)),
        betas=diffusion.betas,
        model_mean_type=diffusion.model_mean_type,
        model_var_type=diffusion.model_var_type,
        loss_type=diffusion.loss_type,
        rescale_timesteps=True,
        pad_tok_id=diffusion.pad_tok_id,
        token_max_length=diffusion.token_max_length,
        model_arch=diffusion.model_arch,
    )
    sd.rescale_timesteps = True
    return sd


def eos_ids(tokenizer):
    ids = [tokenizer.convert_tokens_to_ids("</S>"), tokenizer.convert_tokens_to_ids("</s>"), tokenizer.eos_token_id]
    return sorted({x for x in ids if x is not None and x != tokenizer.unk_token_id})


def parts(model):
    inner = model.module if hasattr(model, "module") else model
    return inner, inner.input_transformers.led.encoder, inner.input_transformers


# ----------------------------------------------------------------------------- z_plan without DDIM
def _call_model(model, x, ts, model_kwargs):
    """Same call as respace._WrappedModel: model(decoder_inputs_embeds=x, timesteps=ts, **kwargs)."""
    try:
        return model(decoder_inputs_embeds=x, timesteps=ts, **model_kwargs)
    except TypeError as e:
        if "self_conditions" in str(e):
            kw = dict(model_kwargs, self_conditions=th.zeros_like(x))
            return model(decoder_inputs_embeds=x, timesteps=ts, **kw)
        raise


@th.no_grad()
def zplan_single_pass(model, diffusion, model_kwargs, batch_size, prefix_len, d):
    """
    z_plan from ONE forward pass. If z_plan depends only on the source (expected from
    transformer_model_long_mem.py), x_t and t do not matter; check_allclose verifies it.
    """
    dev = dist_util.dev()
    x = th.randn(batch_size, prefix_len, d, device=dev)
    t = th.full((batch_size,), diffusion.num_timesteps - 1, device=dev, dtype=th.long)
    out = _call_model(model, x, diffusion._scale_timesteps(t), dict(model_kwargs))
    if not (isinstance(out, (tuple, list)) and len(out) >= 2):
        raise RuntimeError("model forward did not return (model_output, z_plan); adapt _call_model")
    return out[1]


@th.no_grad()
def ddim_prefix(spaced_diffusion, model, model_kwargs, shape, eta=0.0):
    """Original path of inference_main_mem.py: returns (sample1, z_plan)."""
    return spaced_diffusion.ddim_sample_loop(
        model, shape, clip_denoised=False, denoised_fn=None,
        model_kwargs=dict(model_kwargs), device=dist_util.dev(), progress=False, eta=eta)


@th.no_grad()
def generate(encoder, decoder_model, prefix, input_ids, attention_mask, ours, eos):
    enc = encoder(input_ids=input_ids, attention_mask=attention_mask, global_attention_mask=_gmask(input_ids),
                  return_dict=True).last_hidden_state
    enc_aug = th.cat([prefix.to(enc.dtype), enc], dim=1)
    pmask = th.ones(prefix.shape[:2], device=enc.device, dtype=attention_mask.dtype)
    attn = th.cat([pmask, attention_mask], dim=1)
    return decoder_model.generate(
        encoder_outputs=BaseModelOutput(last_hidden_state=enc_aug),
        attention_mask=attn,
        max_new_tokens=ours.gen_max_len,
        num_beams=ours.num_beams,
        no_repeat_ngram_size=ours.no_repeat_ngram_size,
        repetition_penalty=ours.repetition_penalty,
        min_length=ours.min_length,
        length_penalty=ours.length_penalty,
        eos_token_id=eos,
        early_stopping=True,
        # the training code may set config.use_cache=False (gradient checkpointing); without the cache,
        # every decoding step re-runs the decoder over all previous tokens and the 16K-token cross-attention
        use_cache=True,
    )


# ----------------------------------------------------------------------------- fast path
def build_fast_led(inner):
    """
    The project's own LED class (modeling_longformer) encodes 16K tokens ~50x slower than the Hugging Face
    LED and has no KV cache. Build a Hugging Face LEDForConditionalGeneration with the SAME weights for the
    encoder and for generation. Equivalence is checked by verify_fast() before it is used.
    """
    from transformers import LEDConfig, LEDForConditionalGeneration
    src = inner.input_transformers
    cfg = LEDConfig.from_dict(src.config.to_dict())
    cfg.use_cache = True
    fast = LEDForConditionalGeneration(cfg)
    sd = src.state_dict()
    missing, unexpected = fast.load_state_dict(sd, strict=False)
    if len(missing) > 4:                      # try the usual prefix difference model.* <-> led.*
        alt = {(k.replace("model.", "led.", 1) if k.startswith("model.") else k): v for k, v in sd.items()}
        m2, u2 = fast.load_state_dict(alt, strict=False)
        if len(m2) < len(missing):
            missing, unexpected = m2, u2
    # tied / buffer keys are fine; anything else means the architectures differ
    real_missing = [k for k in missing if not k.endswith(("final_logits_bias", "embed_tokens.weight", "lm_head.weight"))]
    dev = next(src.parameters()).device
    fast.to(dev).eval()
    return fast, {"missing": list(missing), "unexpected": list(unexpected), "missing_relevant": real_missing,
                  "attention_window": getattr(cfg, "attention_window", None)}


GLOBAL_ATTN, IS_V2 = False, False


def _gmask(input_ids):
    if not GLOBAL_ATTN:
        return None
    g = th.zeros_like(input_ids); g[:, 0] = 1
    return g


@th.no_grad()
def fast_encode(fast, input_ids, attention_mask):
    return fast.get_encoder()(input_ids=input_ids, attention_mask=attention_mask, global_attention_mask=_gmask(input_ids),
                              return_dict=True).last_hidden_state


@th.no_grad()
def zplan_from_encoder(inner, enc, attention_mask):
    """
    z_plan from precomputed encoder states, following the forward pass of transformer_model_long_mem.py:
    build_chunk_memory -> compute_reasoning_query -> mem (top-k Hopfield) -> reasoning_module.
    Returns None if the project's model does not expose these methods.
    """
    if hasattr(inner, "compute_prefix"):                 # v2
        return inner.compute_prefix(enc, attention_mask)[0]
    need = ["build_chunk_memory", "compute_reasoning_query", "mem", "reasoning_module"]
    if not all(hasattr(inner, n) for n in need):
        return None
    mem_states, mem_mask = inner.build_chunk_memory(enc, attention_mask)
    q = inner.compute_reasoning_query(enc, attention_mask)
    M_k, _ = inner.mem(q, mem_states, top_k=getattr(inner, "top_k", 8), attn_mask=mem_mask)
    return inner.reasoning_module(enc, M_k)


@th.no_grad()
def generate_from_enc(fast, prefix, enc, attention_mask, ours, eos):
    holder = getattr(fast, "hyre_gate_holder", None)
    if holder is not None:            # gated prefix (hyre_v2 prefix="gated"): not concatenated to the source
        holder["prefix"] = prefix if prefix is not None and prefix.size(1) > 0 else None
        try:
            return fast.generate(
                encoder_outputs=BaseModelOutput(last_hidden_state=enc), attention_mask=attention_mask,
                max_new_tokens=ours.gen_max_len, num_beams=ours.num_beams, no_repeat_ngram_size=ours.no_repeat_ngram_size,
                repetition_penalty=ours.repetition_penalty, min_length=ours.min_length, length_penalty=ours.length_penalty,
                eos_token_id=eos, early_stopping=True, use_cache=True)
        finally:
            holder["prefix"] = None
    enc_aug = th.cat([prefix.to(enc.dtype), enc], dim=1)
    pmask = th.ones(prefix.shape[:2], device=enc.device, dtype=attention_mask.dtype)
    attn = th.cat([pmask, attention_mask], dim=1)
    return fast.generate(
        encoder_outputs=BaseModelOutput(last_hidden_state=enc_aug), attention_mask=attn,
        max_new_tokens=ours.gen_max_len, num_beams=ours.num_beams, no_repeat_ngram_size=ours.no_repeat_ngram_size,
        repetition_penalty=ours.repetition_penalty, min_length=ours.min_length, length_penalty=ours.length_penalty,
        eos_token_id=eos, early_stopping=True, use_cache=True)


def verify_fast(model, diffusion, inner, encoder, decoder_model, fast, b, prefix_len, d, ours, eos, tok, n=2):
    """Slow (project code) vs fast path on n documents: encoder states, z_plan, and generated summaries."""
    ids, am = b["input_ids"][:n], b["attention_mask"][:n]
    with th.no_grad():
        enc_slow = encoder(input_ids=ids, attention_mask=am, global_attention_mask=_gmask(ids),
                           return_dict=True).last_hidden_state
        enc_fast = fast_encode(fast, ids, am)
        if GLOBAL_ATTN:   # the project's forward() encodes without global attention: compare on the same states
            z_slow = zplan_from_encoder(inner, enc_slow, am)
        else:
            z_slow = zplan_single_pass(model, diffusion, {"input_ids": ids, "attention_mask": am}, ids.size(0), prefix_len, d)
        z_fast = zplan_from_encoder(inner, enc_fast, am)
        if z_fast is None:
            z_fast = z_slow
        g_slow = generate(encoder, decoder_model, z_slow, ids, am, ours, eos)
        g_fast = generate_from_enc(fast, z_fast, enc_fast, am, ours, eos)
    same = sum(decode_ids(tok, a.cpu()) == decode_ids(tok, c.cpu()) for a, c in zip(g_slow, g_fast))
    m = am.bool().unsqueeze(-1)
    return {"max_abs_diff_encoder": ((enc_slow - enc_fast).abs() * m).max().item(),
            "max_abs_diff_zplan": (z_slow - z_fast).abs().max().item(),
            "identical_summaries": int(same), "n": int(ids.size(0))}


def decode_ids(tokenizer, ids):
    """Identical to _decode_sequences in inference_main_mem.py."""
    ids = np.asarray(ids)
    ids = ids[ids > 2]
    return tokenizer.decode(ids.tolist(), skip_special_tokens=True)


# ----------------------------------------------------------------------------- data
def doc_uid(input_ids_row, attention_row):
    n = int(attention_row.sum().item())
    return hashlib.sha1(input_ids_row[:n].cpu().numpy().astype(np.int64).tobytes()).hexdigest()[:16]


def iterate_docs(args, tokenizer, ours, num_workers=None):
    """
    Yields every document of the split exactly once, in loader order (idx = position in the split).
    Stops when the loader is exhausted, when the FIRST document appears again (wrap-around of an
    infinite loader), or at max_docs. Genuine duplicate documents inside a split are kept.
    Each yielded item: dict(input_ids, attention_mask, gt_ids, uids, idxs) on device.
    """
    loader = get_dataloader_summ(args, tokenizer, ours.split,
                                 num_workers if num_workers is not None else getattr(args, "num_workers", 0), False)
    first, idx, kept = None, 0, 0
    dev = dist_util.dev()
    it = iter(loader) if not hasattr(loader, "__next__") else loader
    while True:
        try:
            batch = next(it)
        except StopIteration:
            return
        if isinstance(batch, (tuple, list)):
            batch = batch[0]
        ids, am = batch["input_ids"], batch["attention_mask"]
        gt = batch["decoder_input_ids2"]
        sel, uids, idxs = [], [], []
        wrapped = False
        for i in range(ids.size(0)):
            u = doc_uid(ids[i], am[i])
            if first is None:
                first = u
            elif u == first:
                wrapped = True
                break
            if idx % ours.stride == 0:
                sel.append(i); uids.append(u); idxs.append(idx)
            idx += 1
        if sel:
            s = th.tensor(sel)
            yield {"input_ids": ids[s].to(dev), "attention_mask": am[s].to(dev), "gt_ids": gt[s],
                   "uids": uids, "idxs": idxs}
            kept += len(sel)
        if wrapped:
            logger.log(f"[data] loader wrapped around after {idx} documents; stopping")
            return
        if ours.max_docs and kept >= ours.max_docs:
            return


class Timer:
    def __enter__(self):
        th.cuda.synchronize()
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        th.cuda.synchronize()
        self.dt = time.perf_counter() - self.t
