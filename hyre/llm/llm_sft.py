"""
llm_sft.py — supervised fine-tuning of a decoder-only LLM (Qwen3-0.6B / 1.7B ...) for one summarisation dataset,
with the protocol of llm_data.py. Plain PyTorch loop (no accelerate / Trainer needed on the offline server):
full fine-tuning, fp32 master weights + bf16 autocast, gradient checkpointing, AdamW, linear warm-up + cosine decay,
loss on the summary tokens only, normalised by the number of summary tokens of the whole accumulated batch.
Logits are computed ONLY at the summary positions (a 16K prompt x 151K vocabulary would need ~10 GB for logits).

Saves --n_saves evenly spaced checkpoints <out>/checkpoint-<step>/ (model + tokenizer + sft_config.json, loadable
by llm_infer.py); checkpoint selection on validation is done by the pipeline, as for every other system.
Resumes from <out>/state_latest.pt (optimizer, step, data order).

  python llm/llm_sft.py --model /path/Qwen3-0.6B --dataset booksum --train <raw train.jsonl> --out <dir> \
      --epochs 2 --lr 2e-5 --micro 1 --accum 16
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch as th
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_data  # noqa: E402


def collate(items, pad_id):
    L = max(len(x) for x, _ in items)
    ids = th.full((len(items), L), pad_id, dtype=th.long)
    am = th.zeros((len(items), L), dtype=th.long)
    labels = th.full((len(items), L), -100, dtype=th.long)
    for i, (x, n_prompt) in enumerate(items):
        x = th.tensor(x)
        ids[i, : len(x)] = x; am[i, : len(x)] = 1
        labels[i, n_prompt: len(x)] = x[n_prompt:]
    return ids, am, labels


def summary_loss_sum(model, ids, am, labels):
    """Sum of the token cross-entropies over the summary tokens, and their number."""
    h = model.get_decoder()(input_ids=ids, attention_mask=am).last_hidden_state
    tgt = labels[:, 1:]
    sel = tgt != -100
    logits = model.get_output_embeddings()(h[:, :-1][sel]).float()
    return F.cross_entropy(logits, tgt[sel], reduction="sum"), int(sel.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local folder of the base LLM")
    ap.add_argument("--dataset", required=True, choices=sorted(llm_data.INSTRUCTION))
    ap.add_argument("--train", required=True, help="raw train file (same format as the test file)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_src", type=int, default=16384)
    ap.add_argument("--max_tgt", type=int, default=1024)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--micro", type=int, default=1)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--n_saves", type=int, default=4)
    ap.add_argument("--max_train_docs", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=10708)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    set_seed(a.seed)
    th.backends.cuda.matmul.allow_tf32 = True
    dev = th.device("cuda" if th.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pb = llm_data.PromptBuilder(tok, a.dataset, a.max_src)
    recs = llm_data.read_raw(a.train)
    if a.max_train_docs:
        recs = recs[: a.max_train_docs]
    try:
        import flash_attn  # noqa: F401
        attn = "flash_attention_2"
    except ImportError:
        attn = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=th.float32, attn_implementation=attn).to(dev)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    per_step = a.micro * a.accum
    steps_per_epoch = math.ceil(len(recs) / per_step)
    total = math.ceil(steps_per_epoch * a.epochs)
    warm = max(1, math.ceil(a.warmup_ratio * total))
    save_at = sorted({math.ceil(total * (i + 1) / a.n_saves) for i in range(a.n_saves)})
    info = {"base_model": a.model, "dataset": a.dataset, "n_train_docs": len(recs), "optimizer_steps": total,
            "effective_batch_docs": per_step, "warmup_steps": warm, "schedule": "linear warm-up, cosine decay to 0",
            "save_at_steps": save_at, "attn_implementation": attn,
            "precision": "fp32 weights, bf16 autocast" if dev.type == "cuda" else "fp32 (cpu)",
            "params_M": sum(p.numel() for p in model.parameters()) / 1e6, "args": vars(a), "protocol": pb.protocol()}
    json.dump(info, open(os.path.join(a.out, "sft_config.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in info.items() if k != "protocol"}, indent=1), flush=True)

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = th.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                         lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    step = 0
    st = os.path.join(a.out, "state_latest.pt")
    if os.path.exists(st):
        s = th.load(st, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); step = s["step"]
        print(f"[sft] resumed from step {step}", flush=True)

    def order(epoch):                                  # deterministic shuffle per epoch (resume-safe)
        idx = list(range(len(recs)))
        random.Random(a.seed + epoch).shuffle(idx)
        return idx

    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        return a.lr * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))

    def save(s):
        d = os.path.join(a.out, f"checkpoint-{s}")
        model.save_pretrained(d, safe_serialization=True)
        tok.save_pretrained(d)
        json.dump(dict(info, step=s), open(os.path.join(d, "sft_config.json"), "w"), indent=2)
        tmp = st + ".tmp"
        th.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": s}, tmp)
        os.replace(tmp, st)
        print(f"[sft] saved {d}", flush=True)

    t0, acc_loss, acc_tok, n_log = time.time(), 0.0, 0, 0
    while step < total:
        epoch, pos = divmod(step * per_step, steps_per_epoch * per_step)
        ordr = order(epoch)
        docs = [ordr[(pos + j) % len(recs)] for j in range(per_step)]
        micro_batches = []
        for j in range(0, per_step, a.micro):
            items = []
            for i in docs[j: j + a.micro]:
                p, _ = pb.prompt(recs[i]["source"])
                items.append((p + pb.target(recs[i]["ref"], a.max_tgt), len(p)))
            micro_batches.append(collate(items, tok.pad_token_id))
        n_tok = sum(int((lab[:, 1:] != -100).sum()) for _, _, lab in micro_batches)
        opt.zero_grad(set_to_none=True)
        for ids, am, lab in micro_batches:
            with th.autocast(dev.type, dtype=th.bfloat16, enabled=dev.type == "cuda"):
                ls, _ = summary_loss_sum(model, ids.to(dev), am.to(dev), lab.to(dev))
            (ls / n_tok).backward()
            acc_loss += float(ls.detach())
        acc_tok += n_tok
        gn = th.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.step()
        step += 1; n_log += 1
        if step % a.log_every == 0 or step <= 3:
            dt = (time.time() - t0) / n_log
            print(json.dumps({"step": step, "loss": round(acc_loss / max(acc_tok, 1), 4), "grad_norm": round(float(gn), 3),
                              "lr": lr_at(step - 1), "sec_per_step": round(dt, 2),
                              "eta_h": round(dt * (total - step) / 3600, 2)}), flush=True)
            t0, acc_loss, acc_tok, n_log = time.time(), 0.0, 0, 0
        if step in save_at:
            save(step)
    open(os.path.join(a.out, "DONE"), "w").write(str(total))


if __name__ == "__main__":
    main()
