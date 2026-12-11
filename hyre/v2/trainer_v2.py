"""
trainer_v2.py — single-GPU trainer for HyRe-DDPM v2.

* steps = optimizer steps; warm-up + linear decay applied as a multiplier of EACH group's own lr
* gradient routing: the auxiliary losses (plan regression, denoising) never update the decoder;
  the AR loss updates the plan/prefix modules and (dec_mode xattn/full) the decoder
* EMA with warm-up decay min(ema, (1+n)/(10+n)); saves raw (model_*.pt) and EMA (ema_<rate>_*.pt) weights,
  only the parameters that are trained (the rest = the LED initialisation, rebuilt at load time)
* fixed validation set (n_val_batches batches): teacher-forced AR loss WITH and WITHOUT the prefix
  -> "val_gain" = how much the prefix lowers the loss; logged to <out>/log.jsonl
* resumes from <out>/state_latest.pt
"""
import json
import math
import os
import time

import torch as th

import hyre_v2


class TrainerV2:
    def __init__(self, model, diffusion, train, val, new_params, dec_params, a):
        self.m, self.diff, self.train_it, self.a = model, diffusion, train, a
        self.dev = next(model.parameters()).device
        self.new_params, self.dec_params = new_params, dec_params
        self.params = new_params + dec_params
        lat = getattr(model, "latent", None)
        mult = float((getattr(model, "v2_cfg", {}) or {}).get("latent_lr_mult", 1.0))
        if lat is not None and mult != 1.0:                 # latent modules (stochastic plan) with their own lr
            lat_ids = {id(p) for p in lat.parameters()}
            lat_p = [p for p in new_params if id(p) in lat_ids]
            new_p = [p for p in new_params if id(p) not in lat_ids]
            groups = [{"params": new_p, "lr": a.lr, "base_lr": a.lr, "weight_decay": a.weight_decay},
                      {"params": lat_p, "lr": a.lr * mult, "base_lr": a.lr * mult, "weight_decay": a.weight_decay}]
        else:
            groups = [{"params": new_params, "lr": a.lr, "base_lr": a.lr, "weight_decay": a.weight_decay}]
        if dec_params:
            groups.append({"params": dec_params, "lr": a.dec_lr, "base_lr": a.dec_lr, "weight_decay": a.weight_decay})
        self.opt = th.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
        self.names = [n for n, p in model.named_parameters() if p.requires_grad]
        self.ema = [p.detach().clone() for _, p in self._named_trainable()]
        self.step = 0
        self.val = [next(val) for _ in range(a.n_val_batches)]
        self.log_path = os.path.join(a.out, "log.jsonl")
        self._resume()

    def _named_trainable(self):
        return [(n, p) for n, p in self.m.named_parameters() if p.requires_grad]

    # ------------------------------------------------------------------ io
    def _state(self, params):
        return {n: t.detach().to("cpu", copy=True) for (n, _), t in zip(self._named_trainable(), params)}

    def save(self):
        out = self.a.out
        cur = [p for _, p in self._named_trainable()]
        th.save(self._state(cur), os.path.join(out, f"model_{self.step:06d}.pt"))
        th.save(self._state(self.ema), os.path.join(out, f"ema_{self.a.ema}_{self.step:06d}.pt"))
        tmp = os.path.join(out, "state_latest.pt.tmp")
        th.save({"step": self.step, "opt": self.opt.state_dict(), "ema": self._state(self.ema),
                 "model": self._state(cur)}, tmp)
        os.replace(tmp, os.path.join(out, "state_latest.pt"))
        print(f"[v2] saved step {self.step}")

    def _resume(self):
        f = os.path.join(self.a.out, "state_latest.pt")
        if not os.path.exists(f):
            return
        s = th.load(f, map_location="cpu")
        named = dict(self._named_trainable())
        for n, t in s["model"].items():
            named[n].data.copy_(t.to(self.dev))
        for e, (n, _) in zip(self.ema, self._named_trainable()):
            e.copy_(s["ema"][n].to(self.dev))
        self.opt.load_state_dict(s["opt"])
        self.step = s["step"]
        print(f"[v2] resumed from step {self.step}")

    def log(self, rec):
        rec["step"] = self.step
        print("[v2] " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}))
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    # ------------------------------------------------------------------ helpers
    def _batch(self, b):
        keys = ["input_ids", "attention_mask", "decoder_input_ids", "decoder_input_ids2"]
        return {k: b[k].to(self.dev, non_blocking=True) for k in keys}

    def _lr_mult(self):
        a, s = self.a, self.step
        if s < a.warmup:
            return (s + 1) / a.warmup
        return max(0.0, (a.total_steps - s) / max(1, a.total_steps - a.warmup))

    def _autocast(self):
        return th.autocast("cuda", dtype=th.bfloat16, enabled=bool(self.a.bf16))

    @th.no_grad()
    def evaluate(self):
        self.m.eval()
        cfg = self.m.v2_cfg
        keep = cfg["prefix"]
        runs = [(keep, None, "val_ar"), ("none", None, "val_ar_noprefix")]
        if keep == "latent":       # val_ar = prior sample (what inference uses); posterior = oracle; zero = mean-like
            runs += [(keep, "posterior", "val_ar_posterior"), (keep, "zero", "val_ar_zerolatent")]
        tot = {k: 0.0 for _, _, k in runs}
        lat_keep = cfg.get("latent_eval", "prior")
        for b in self.val:
            b = self._batch(b[0] if isinstance(b, (tuple, list)) else b)
            t = th.zeros(b["input_ids"].size(0), dtype=th.long, device=self.dev)
            for mode, lat, key in runs:
                cfg["prefix"] = mode
                cfg["latent_eval"] = lat or lat_keep
                with self._autocast():
                    tot[key] += float(hyre_v2.training_losses_v2(self.diff, self.m, b, t, ar_only=True)["loss_ar"])
        cfg["prefix"], cfg["latent_eval"] = keep, lat_keep
        n = len(self.val)
        r = {k: v / n for k, v in tot.items()}
        r["val_gain"] = r["val_ar_noprefix"] - r["val_ar"]
        self.m.train()
        return r

    # ------------------------------------------------------------------ profiling
    def profile(self, n):
        """Times each part of a training micro-step (data, encoder, plan, AR fwd, denoiser fwd, backward)."""
        import hyre_v2 as h
        sync = th.cuda.synchronize
        self.m.train()
        orig_enc, orig_plan = self.m.encode_v2, self.m.compute_prefix
        tm = {}

        def timed(name, fn):
            def w(*x, **k):
                sync(); t = time.time(); r = fn(*x, **k); sync()
                tm[name] = tm.get(name, 0.0) + time.time() - t
                return r
            return w
        self.m.encode_v2, self.m.compute_prefix = timed("encoder", orig_enc), timed("plan", orig_plan)
        led = self.m.input_transformers
        led_fwd = led.forward
        led.forward = timed("ar_forward(decoder)", led_fwd)
        per_batch = []
        for i in range(n):
            before = dict(tm)
            t = time.time(); b = next(self.train_it); tm["data"] = tm.get("data", 0.0) + time.time() - t
            b = self._batch(b[0] if isinstance(b, (tuple, list)) else b)
            tt = th.randint(0, self.diff.num_timesteps, (b["input_ids"].size(0),), device=self.dev)
            sync(); t = time.time()
            with self._autocast():
                terms = h.training_losses_v2(self.diff, self.m, b, tt)
            sync(); tm["all_forward"] = tm.get("all_forward", 0.0) + time.time() - t
            t = time.time()
            (terms["ar"] + (terms["aux"] if terms["aux"] is not None else 0)).backward()
            sync(); tm["backward"] = tm.get("backward", 0.0) + time.time() - t
            self.opt.zero_grad(set_to_none=True)
            cur = {k: v - before.get(k, 0.0) for k, v in tm.items()}
            per_batch.append(cur["data"] + cur["all_forward"] + cur["backward"])
            print(f"[profile] micro-batch {i + 1}/{n} (this batch): " + ", ".join(f"{k} {v:.2f}s" for k, v in cur.items())
                  + f" | peak mem {th.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        B = b["input_ids"].size(0)
        steady = per_batch[1:] or per_batch          # the first batch includes CUDA warm-up / kernel JIT
        per_doc = sum(steady) / len(steady) / B
        step = per_doc * self.a.micro * self.a.accum
        print(f"[profile] first batch {per_batch[0]:.0f}s (warm-up); steady state ~{per_doc:.2f} s/doc -> "
              f"~{step:.0f} s per optimizer step ({self.a.micro * self.a.accum} docs); "
              f"{self.a.total_steps} steps ~{step * self.a.total_steps / 3600:.1f} h")
        self.m.encode_v2, self.m.compute_prefix, led.forward = orig_enc, orig_plan, led_fwd

    # ------------------------------------------------------------------ loop
    def run(self):
        a = self.a
        self.m.train()
        if self.step == 0:
            ev = self.evaluate()
            self.log({"event": "start", **ev})
            lnv = math.log(self.m.input_transformers.config.vocab_size)
            if ev["val_ar_noprefix"] > 0.8 * lnv and os.environ.get("V2_SKIP_SANITY") != "1":
                raise SystemExit(f"validation loss of the LED initialisation WITHOUT prefix is {ev['val_ar_noprefix']:.2f} "
                                 f"(a fine-tuned LED gives ~1.5; ~ln|V| means random weights): the LED weights "
                                 f"were not loaded correctly. Not training.")
            self.save()
        route = bool(self.dec_params)            # need to keep aux gradients out of the decoder
        t0, acc, n_acc = time.time(), {}, 0
        while self.step < a.total_steps:
            self.opt.zero_grad(set_to_none=True)
            for _ in range(a.accum):
                b = next(self.train_it)
                b = self._batch(b[0] if isinstance(b, (tuple, list)) else b)
                t = th.randint(0, self.diff.num_timesteps, (b["input_ids"].size(0),), device=self.dev)
                with self._autocast():
                    terms = hyre_v2.training_losses_v2(self.diff, self.m, b, t)
                ar, aux = terms["ar"] / a.accum, (terms["aux"] / a.accum if terms["aux"] is not None else None)
                if aux is None:
                    ar.backward()
                elif route:
                    # keep the auxiliary gradients out of the decoder. backward(inputs=...) is not allowed with
                    # (reentrant) gradient checkpointing, so: save the decoder grads, backward aux, restore them,
                    # then backward the AR loss (which does update the decoder)
                    saved = [None if p.grad is None else p.grad.clone() for p in self.dec_params]
                    aux.backward(retain_graph=True)
                    for p, g in zip(self.dec_params, saved):
                        p.grad = g
                    ar.backward()
                else:
                    (ar + aux).backward()
                for k, v in terms.items():
                    if k.startswith("loss_"):
                        acc[k] = acc.get(k, 0.0) + float(v.detach()) / a.accum
            gn = th.nn.utils.clip_grad_norm_(self.params, a.clip) if a.clip > 0 else th.tensor(0.0)
            mult = self._lr_mult()
            for g in self.opt.param_groups:
                g["lr"] = g["base_lr"] * mult
            self.opt.step()
            self.step += 1
            decay = min(a.ema, (1 + self.step) / (10 + self.step))
            with th.no_grad():
                for e, (_, p) in zip(self.ema, self._named_trainable()):
                    e.mul_(decay).add_(p.detach(), alpha=1 - decay)
            n_acc += 1
            if self.step % a.log_every == 0 or self.step <= 3:          # first steps: show speed early
                dt = (time.time() - t0) / n_acc
                self.log({**{k: v / n_acc for k, v in acc.items()}, "grad_norm": float(gn), "lr_mult": mult,
                          "sec_per_step": dt, "eta_h": dt * (a.total_steps - self.step) / 3600})
                t0, acc, n_acc = time.time(), {}, 0
            if self.step % a.eval_every == 0 or self.step == a.total_steps:
                self.log({"event": "eval", **self.evaluate()})
            if self.step % a.save_every == 0 or self.step == a.total_steps:
                self.save()
