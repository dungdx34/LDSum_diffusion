"""
diag_speed.py — why is HyRe generation ~30x slower than plain LED? Measures, on the same 2 documents:
  * time of the encoder, of the z_plan forward pass, and of generate() with a fixed number of new tokens
  * how many times the ENCODER runs during generate()        (should be 0: encoder_outputs are given)
  * the length of decoder_input_ids at each decoder call      (should be 1 when the KV cache works)
  * the same generate() with the plain initialization LED     (pretrained_primer)
and prints the class / cache / gradient-checkpointing settings of the decoder model.

  cd <project> && HYRE_REPO=$PWD python <hyre_scripts>/diag_speed.py --ckpt <ema.pt> --split test --batch_size 2
"""
import json

import torch as th
from transformers import AutoModelForSeq2SeqLM

import hyre_common as hc


def extra(p):
    p.add_argument("--new_tokens", type=int, default=64)


def main():
    ours, args = hc.parse_args(extra)
    ours.max_docs = ours.batch_size
    args, model, diffusion, tok, _ = hc.load_model(ours, args)
    inner, encoder, dec = hc.parts(model)
    eos = hc.eos_ids(tok)
    d = inner.input_transformers.led.shared.weight.shape[1]
    L_p = getattr(inner, "prefix_length", None) or args.sequence_len
    b = next(hc.iterate_docs(args, tok, ours))
    ids, am = b["input_ids"], b["attention_mask"]
    B = ids.size(0)
    info = {"decoder_model_class": type(dec).__name__, "module": type(dec).__module__,
            "config.use_cache": getattr(dec.config, "use_cache", None),
            "gradient_checkpointing": getattr(dec, "is_gradient_checkpointing", None),
            "training_flag": dec.training, "dtype": str(next(dec.parameters()).dtype),
            "src_len": [int(x) for x in am.sum(1)]}

    with th.no_grad():
        with hc.Timer() as t1:
            enc = encoder(input_ids=ids, attention_mask=am, return_dict=True).last_hidden_state
        with hc.Timer() as t2:
            z = hc.zplan_single_pass(model, diffusion, {"input_ids": ids, "attention_mask": am}, B, L_p, d)
    info["sec_encoder"], info["sec_zplan_forward"] = t1.dt, t2.dt

    # hooks: count encoder calls and record decoder_input_ids lengths during generate
    calls = {"encoder": 0, "dec_len": []}
    h1 = encoder.register_forward_hook(lambda m, i, o: calls.__setitem__("encoder", calls["encoder"] + 1))
    dec_mod = dec.get_decoder() if hasattr(dec, "get_decoder") else None

    def pre(m, a, k):
        x = k.get("input_ids", a[0] if a else None)
        if x is None:
            x = k.get("inputs_embeds")
        if x is not None:
            calls["dec_len"].append(int(x.shape[1]))
    h2 = dec_mod.register_forward_pre_hook(pre, with_kwargs=True) if dec_mod is not None else None

    ours.gen_max_len, ours.min_length = ours.new_tokens, ours.new_tokens   # force exactly new_tokens steps
    with hc.Timer() as t3:
        g = hc.generate(encoder, dec, z, ids, am, ours, eos)
    h1.remove()
    if h2:
        h2.remove()
    info.update({"sec_generate_hyre": t3.dt, "generated_tokens": int(g.shape[1]),
                 "encoder_calls_during_generate": calls["encoder"],
                 "decoder_input_len_first_steps": calls["dec_len"][:6],
                 "decoder_input_len_last_steps": calls["dec_len"][-3:]})

    led = AutoModelForSeq2SeqLM.from_pretrained(args.pretrained_primer).to(ids.device).eval()
    vocab = led.config.vocab_size
    x = ids.clone(); x[x >= vocab] = led.config.pad_token_id
    gm = th.zeros_like(x); gm[:, 0] = 1
    with hc.Timer() as t4, th.no_grad():
        led.generate(input_ids=x, attention_mask=am, global_attention_mask=gm, max_new_tokens=ours.new_tokens,
                     min_length=ours.new_tokens, num_beams=ours.num_beams, no_repeat_ngram_size=ours.no_repeat_ngram_size,
                     repetition_penalty=ours.repetition_penalty, early_stopping=True)
    info["sec_generate_plain_led"] = t4.dt
    info["slowdown_hyre_vs_led"] = t3.dt / t4.dt
    print(json.dumps(info, indent=2))
    if calls["encoder"] > 1:
        print("=> the encoder is re-run inside generate(): encoder_outputs are not reused")
    if calls["dec_len"] and max(calls["dec_len"][1:] or [1]) > 1:
        print("=> decoder_input_ids grow at every step: the KV cache is NOT used")


if __name__ == "__main__":
    main()
