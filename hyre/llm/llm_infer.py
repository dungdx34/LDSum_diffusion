"""
llm_infer.py — summaries from a (fine-tuned or base) decoder-only LLM with the protocol of llm_data.py.
Output = outputs.jsonl in the format of infer_no_ddim.py (idx, gen, ref, src_len ...) + config.json with the full
protocol (prompt rendered verbatim, truncation, decoding), so rescore.py / bootstrap.py work unchanged.

Decoding presets (--decoding):
  hyre   the settings used for LED and HyRe: 4 beams, no_repeat_ngram 4, repetition_penalty 1.5, length_penalty 1
  plain  4 beams, no n-gram blocking, no repetition penalty
The n-gram blocking and the repetition penalty act on the GENERATED tokens only (custom logits processors),
exactly what they act on in the encoder-decoder LED (its decoder sequence = the summary). Hugging Face's own
processors would act on prompt + summary for a decoder-only model: they would penalise every word of the
16K-token source and block every 4-gram of it (and run on the CPU over 16K tokens at every step).
max_new_tokens 512 for both (LED/HyRe: 512). Choose between presets on VALIDATION only.

  python llm/llm_infer.py --model <ckpt dir> --dataset booksum --input <raw test.jsonl> --out <dir> \
      [--stride 5 --max_docs 200] --batch_size 4
"""
import argparse
import json
import os
import sys
import time

import torch as th
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_data  # noqa: E402

DEV = th.device("cuda" if th.cuda.is_available() else "cpu")
class GenNoRepeatNGram:
    """no_repeat_ngram_size over the generated tokens only (input_ids[:, start:])."""

    def __init__(self, n, start):
        self.n, self.start = n, start

    def __call__(self, input_ids, scores):
        n = self.n
        gen = input_ids[:, self.start:]
        if gen.size(1) + 1 < n:
            return scores
        rows = gen.tolist()
        for i, g in enumerate(rows):
            prefix = tuple(g[len(g) - n + 1:])
            banned = [g[j + n - 1] for j in range(len(g) - n + 1) if tuple(g[j: j + n - 1]) == prefix]
            if banned:
                scores[i, banned] = -float("inf")
        return scores


class GenRepetitionPenalty:
    """repetition_penalty over the generated tokens only (same formula as Hugging Face's processor)."""

    def __init__(self, penalty, start):
        self.p, self.start = penalty, start

    def __call__(self, input_ids, scores):
        gen = input_ids[:, self.start:]
        if gen.size(1) == 0:
            return scores
        sc = th.gather(scores, 1, gen)
        sc = th.where(sc < 0, sc * self.p, sc / self.p)
        return scores.scatter(1, gen, sc)


PRESETS = {
    "hyre": dict(num_beams=4, no_repeat_ngram_size=4, repetition_penalty=1.5, length_penalty=1.0),
    "plain": dict(num_beams=4, no_repeat_ngram_size=0, repetition_penalty=1.0, length_penalty=1.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, choices=sorted(llm_data.INSTRUCTION))
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_src", type=int, default=16384)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--decoding", choices=sorted(PRESETS), default="hyre")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max_docs", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pb = llm_data.PromptBuilder(tok, a.dataset, a.max_src)
    try:
        import flash_attn  # noqa: F401
        attn = "flash_attention_2"
    except ImportError:
        attn = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=th.bfloat16, attn_implementation=attn).to(DEV).eval()
    recs = [r for r in llm_data.read_raw(a.input) if r["idx"] % a.stride == 0]
    if a.max_docs:
        recs = recs[: a.max_docs]
    gen_kw = dict(PRESETS[a.decoding], max_new_tokens=a.max_new_tokens, do_sample=False, early_stopping=True,
                  eos_token_id=pb.end + ([tok.eos_token_id] if tok.eos_token_id not in pb.end else []),
                  pad_token_id=tok.pad_token_id)
    t0, n_trunc = time.time(), 0
    with open(os.path.join(a.out, "outputs.jsonl"), "w") as f:
        for s in range(0, len(recs), a.batch_size):
            chunk = recs[s: s + a.batch_size]
            built = [pb.prompt(r["source"]) for r in chunk]
            L = max(len(p) for p, _ in built)
            ids = th.full((len(chunk), L), tok.pad_token_id, dtype=th.long)
            am = th.zeros_like(ids)
            for i, (p, _) in enumerate(built):
                ids[i, L - len(p):] = th.tensor(p); am[i, L - len(p):] = 1
            with th.no_grad():
                kw = dict(gen_kw)
                nr, rp = kw.pop("no_repeat_ngram_size", 0), kw.pop("repetition_penalty", 1.0)
                procs = LogitsProcessorList()
                if rp != 1.0:
                    procs.append(GenRepetitionPenalty(rp, L))
                if nr > 0:
                    procs.append(GenNoRepeatNGram(nr, L))
                out = model.generate(input_ids=ids.to(DEV), attention_mask=am.to(DEV), logits_processor=procs,
                                     no_repeat_ngram_size=0, repetition_penalty=1.0, **kw)
            for i, r in enumerate(chunk):
                g = tok.decode(out[i, L:], skip_special_tokens=True)
                g = g.replace("<think>", " ").replace("</think>", " ")
                n_src = built[i][1]
                n_trunc += n_src > a.max_src
                f.write(json.dumps({"idx": r["idx"], "uid": f"idx{r['idx']}", "gen": " ".join(g.split()), "ref": r["ref"],
                                    "src_len": n_src, "src_tokens_used": min(n_src, a.max_src),
                                    "truncated": n_src > a.max_src,
                                    "gen_len": int((out[i, L:] != tok.pad_token_id).sum())}, ensure_ascii=False) + "\n")
            done = s + len(chunk)
            if done % (10 * a.batch_size) < a.batch_size:
                print(f"{done}/{len(recs)} docs, {(time.time() - t0) / done:.2f} s/doc", flush=True)
    cfg = {"model": a.model, "dataset": a.dataset, "input": a.input, "n_docs": len(recs), "stride": a.stride,
           "share_truncated": n_trunc / max(len(recs), 1), "seconds_per_doc": (time.time() - t0) / max(len(recs), 1),
           "decoding_preset": a.decoding, "generate_kwargs": {k: v for k, v in gen_kw.items()},
           "processors_scope": "no_repeat_ngram / repetition_penalty applied to the generated tokens only",
           "attn_implementation": attn, "dtype": "bfloat16", "protocol": pb.protocol()}
    sft = os.path.join(a.model, "sft_config.json")
    if os.path.exists(sft):
        cfg["fine_tuning"] = json.load(open(sft))
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
