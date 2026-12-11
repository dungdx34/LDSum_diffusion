"""
diag_paths.py — why do infer_no_ddim.py (prefix off) and infer_led.py give different summaries with the same
LED weights? Runs four generation paths on the same documents and reports identical outputs and lengths:

  A  v2 path:        encode the loader's 16K-padded input, generate from encoder_outputs   (infer_no_ddim)
  B  v2 model, generate(input_ids=stripped input, global attention on <s>)
  C  LED from_pretrained, generate(input_ids=stripped input)                               (infer_led)
  D  v2 path, but encode the STRIPPED input, generate from encoder_outputs
Also compares the weights and the generation configs of the two model objects.

  cd <project> && HYRE_REPO=$PWD python <hyre_scripts>/diag_paths.py --ckpt <v2 ema ckpt> --split test --max_docs 16 --batch_size 8
"""
import json

import torch as th
from transformers import AutoModelForSeq2SeqLM
from transformers.modeling_outputs import BaseModelOutput

import hyre_common as hc


def main():
    ours, args = hc.parse_args(lambda p: None)
    args, model, diffusion, tok, ta = hc.load_model(ours, args)
    inner, _, _ = hc.parts(model)
    fast = inner.input_transformers
    fast.config.use_cache = True
    dev = hc.dist_util.dev()
    led = AutoModelForSeq2SeqLM.from_pretrained(args.pretrained_primer).to(dev).eval()
    eos_v2, eos_led = hc.eos_ids(tok), [led.config.eos_token_id]
    sd1, sd2 = fast.state_dict(), led.state_dict()
    wdiff = max(float((sd1[k].float() - sd2[k].float()).abs().max()) for k in sd2 if k in sd1)
    g1 = fast.generation_config.to_dict() if hasattr(fast, "generation_config") else {}
    g2 = led.generation_config.to_dict() if hasattr(led, "generation_config") else {}
    gdiff = {k: (g1.get(k), g2.get(k)) for k in set(g1) | set(g2) if g1.get(k) != g2.get(k)}
    print(json.dumps({"eos_v2_path": eos_v2, "eos_led_path": eos_led, "max_weight_diff": wdiff,
                      "generation_config_diff": gdiff, "tf32": th.backends.cuda.matmul.allow_tf32,
                      "dtype_v2": str(next(fast.parameters()).dtype), "dtype_led": str(next(led.parameters()).dtype)},
                     indent=1, default=str))
    kw = dict(max_new_tokens=ours.gen_max_len, num_beams=ours.num_beams, no_repeat_ngram_size=ours.no_repeat_ngram_size,
              repetition_penalty=ours.repetition_penalty, min_length=ours.min_length,
              length_penalty=ours.length_penalty, early_stopping=True)
    outs = {k: [] for k in "ABCD"}
    for b in hc.iterate_docs(args, tok, ours):
        ids, am = b["input_ids"].to(dev), b["attention_mask"].to(dev)
        vocab = led.config.vocab_size
        rows = [ids[i][(am[i] > 0) & (ids[i] < vocab)] for i in range(ids.size(0))]
        L = max(r.numel() for r in rows)
        x = th.full((len(rows), L), led.config.pad_token_id, dtype=ids.dtype, device=dev)
        m = th.zeros_like(x)
        for i, r in enumerate(rows):
            x[i, : r.numel()] = r; m[i, : r.numel()] = 1
        g = th.zeros_like(x); g[:, 0] = 1
        with th.no_grad():
            enc = hc.fast_encode(fast, ids, am)
            A = fast.generate(encoder_outputs=BaseModelOutput(last_hidden_state=enc), attention_mask=am,
                              eos_token_id=eos_v2, use_cache=True, **kw)
            B = fast.generate(input_ids=x, attention_mask=m, global_attention_mask=g, eos_token_id=eos_led, **kw)
            C = led.generate(input_ids=x, attention_mask=m, global_attention_mask=g, eos_token_id=eos_led, **kw)
            enc_s = fast.get_encoder()(input_ids=x, attention_mask=m, global_attention_mask=g, return_dict=True).last_hidden_state
            D = fast.generate(encoder_outputs=BaseModelOutput(last_hidden_state=enc_s), attention_mask=m,
                              eos_token_id=eos_v2, use_cache=True, **kw)
            ediff = max(float((enc[i, : rows[i].numel()] - enc_s[i, : rows[i].numel()]).abs().max()) for i in range(len(rows)))
        print(f"encoder states, padded vs stripped input: max |diff| = {ediff:.3e}")
        for k, o in zip("ABCD", (A, B, C, D)):
            outs[k] += [tok.decode(s, skip_special_tokens=True).strip() for s in o]
    n = len(outs["A"])
    wl = {k: sum(len(s.split()) for s in v) / n for k, v in outs.items()}
    print(f"\n{n} documents; mean words: {json.dumps({k: round(v, 1) for k, v in wl.items()})}")
    for a, c in [("A", "C"), ("B", "C"), ("D", "C"), ("A", "D"), ("A", "B")]:
        print(f"identical {a} vs {c}: {sum(x == y for x, y in zip(outs[a], outs[c]))}/{n}")


if __name__ == "__main__":
    main()
