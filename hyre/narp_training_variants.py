"""
narp_training_variants.py — drop-in replacement for the NARP block of training_losses()
in src/modeling/diffusion/gaussian_diffusion_mem.py, selected by environment variables, so the
same training script trains every ablation the reviewers asked for.

HOW TO APPLY
  1. In training_losses(), replace the block

        # NARP
        alpha_t = _extract_into_tensor(self.alphas_cumprod, t, z_plan.shape)
        prefix_embeds = (alpha_t * model_out_x_start.detach() + (1.0 - alpha_t) * z_plan.detach())

     by
        prefix_embeds = build_training_prefix(self, t, model_out_x_start, z_plan)

  2. Replace the final combined loss by
        terms["loss"] = combine_losses(self, terms, decoder_nll, tT_loss, decoder_nll2)

  3. `from narp_training_variants import build_training_prefix, combine_losses`
     at the top of gaussian_diffusion_mem.py (copy this file next to it or onto PYTHONPATH).

VARIANTS (env vars, defaults reproduce the current model exactly)
  NARP_MODE=narp        current behaviour: prefix = abar_t*sg(x0_hat) + (1-abar_t)*sg(z_plan)
  NARP_MODE=zplan       prefix = z_plan only (no target information; matches inference alpha=0)
  NARP_MODE=none         no prefix at all (decoder sees only the encoder states): the matched control
                        "LED fine-tuned further with the same data/steps/lr", to show any gain comes from z_plan
  NARP_MODE=masked      x0_hat enters only where abar_t <= NARP_TAU (default 0.1); else z_plan only
  NARP_TAU=0.1
  ZPLAN_GRAD=1          do NOT detach z_plan in the prefix, so the AR loss also trains z_plan
                        (z_plan depends only on the source, so this does not leak the target)
  AUX_ONLY=1            drop the denoising terms (mse incl. t=0 term, prior term) and keep
                        reasoning loss ||x0 - z_plan||^2 + AR losses  (control (a) of Reviewer 4)

Recommended runs (PubMed is the cheapest; same steps / batch / lr as the main model):
  A. NARP_MODE=zplan                      -> "no NARP" ablation and leak-free model
  B. NARP_MODE=zplan AUX_ONLY=1           -> separates denoising loss from reasoning loss
  C. NARP_MODE=zplan ZPLAN_GRAD=1         -> optional
Evaluate every run with infer_no_ddim.py (alpha=0).
"""
import os

import torch as th


def _abar(diffusion, t, shape):
    a = th.as_tensor(diffusion.alphas_cumprod, device=t.device, dtype=th.float32)[t]
    while a.dim() < len(shape):
        a = a[..., None]
    return a.expand(shape)


def build_training_prefix(diffusion, t, x0_hat, z_plan):
    mode = os.environ.get("NARP_MODE", "narp")
    z = z_plan if os.environ.get("ZPLAN_GRAD", "0") == "1" else z_plan.detach()
    if mode == "zplan":
        return z
    if mode == "none":
        return z[:, :0]
    a = _abar(diffusion, t, z_plan.shape).to(z_plan.dtype)
    if mode == "masked":
        tau = float(os.environ.get("NARP_TAU", "0.1"))
        a = a * (a <= tau).to(a.dtype)
    elif mode != "narp":
        raise ValueError(f"unknown NARP_MODE={mode}")
    return a * x0_hat.detach() + (1.0 - a) * z


def combine_losses(diffusion, terms, decoder_nll, tT_loss, decoder_nll2):
    lam_x0 = getattr(diffusion, "lambda_x0", 1.0)
    lam_ar = getattr(diffusion, "lambda_ar", 1.0)
    if os.environ.get("AUX_ONLY", "0") == "1":
        # no denoising objective: keep the auxiliary plan loss, the rounding loss and the AR loss
        return lam_x0 * terms["reasoning"] + lam_ar * decoder_nll + lam_ar * decoder_nll2
    return (terms["mse"] + lam_x0 * terms["reasoning"]
            + lam_ar * (decoder_nll + tT_loss) + lam_ar * decoder_nll2)
