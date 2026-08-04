import copy
import functools
import os

import blobfile as bf
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel.distributed import DistributedDataParallel as DDP
from torch.optim import AdamW

from src.utils import dist_util, logger
from src.utils.fp16_util import (
    make_master_params,
    master_params_to_model_params,
    model_grads_to_master_grads,
    unflatten_master_params,
    zero_grad,
)

from src.modeling.diffusion.nn import update_ema
from src.modeling.diffusion.resample import LossAwareSampler, UniformSampler

import numpy as np

# For ImageNet experiments, this was a good default value.
# We found that the lg_loss_scale quickly climbed to
# 20-21 within the first ~1K steps of training.
INITIAL_LOG_LOSS_SCALE = 20.0

def label_smoothed_nll_loss(lprobs, target, epsilon, ignore_index=-100):
    """
    This function is borrowed from fairseq.
    """
    if target.dim() == lprobs.dim() - 1:
        target = target.unsqueeze(-1)
    nll_loss = -lprobs.gather(dim=-1, index=target)
    smooth_loss = -lprobs.sum(dim=-1, keepdim=True)
    if ignore_index is not None:
        pad_mask = target.eq(ignore_index)
        nll_loss.masked_fill_(pad_mask, 0.0)
        smooth_loss.masked_fill_(pad_mask, 0.0)
        count = (~pad_mask).sum()
    else:
        nll_loss = nll_loss.squeeze(-1)
        smooth_loss = smooth_loss.squeeze(-1)
        count = nll_loss.numel()

    nll_loss = nll_loss.sum() / count
    smooth_loss = smooth_loss.sum() / count
    eps_i = epsilon / lprobs.size(-1)
    loss = (1.0 - epsilon) * nll_loss + eps_i * smooth_loss

    return loss, nll_loss

class Trainer:
    def __init__(
            self,
            *,
            model,
            diffusion,
            data,
            batch_size,
            microbatch,
            lr,
            ema_rate,
            log_interval,
            save_interval,
            resume_checkpoint,
            use_fp16=False,
            fp16_scale_growth=1e-3,
            schedule_sampler=None,
            weight_decay=0.0,
            lr_anneal_steps=0,
            checkpoint_path='',
            gradient_clipping=-1.,
            eval_data=None,
            eval_interval=-1,
            warmup=None,
            gradient_accum=8,       # NEW: gradient accumulation steps
    ):
        self.model = model
        self.diffusion = diffusion
        self.data = data
        self.eval_data = eval_data
        self.batch_size = batch_size
        self.microbatch = microbatch if microbatch > 0 else batch_size
        self.lr = lr
        self.ema_rate = (
            [ema_rate]
            if isinstance(ema_rate, float)
            else [float(x) for x in ema_rate.split(",")]
        )
        self.log_interval = log_interval
        self.eval_interval = eval_interval
        self.save_interval = save_interval
        self.resume_checkpoint = resume_checkpoint
        self.use_fp16 = use_fp16
        self.fp16_scale_growth = fp16_scale_growth
        self.schedule_sampler = schedule_sampler or UniformSampler(diffusion)
        self.weight_decay = weight_decay
        self.lr_anneal_steps = lr_anneal_steps
        self.gradient_clipping = gradient_clipping
        self.warmup = warmup
        self.gradient_accum = gradient_accum

        self.step = 0
        self.resume_step = 0
        self._accum_step = 0
        self.global_batch = self.batch_size * dist.get_world_size()
        self.lg_loss_scale = INITIAL_LOG_LOSS_SCALE
        self.sync_cuda = torch.cuda.is_available()
        self.checkpoint_path = checkpoint_path

        # ── Freeze LED encoder ────────────────────────────────────────────
        # LED encoder đã pretrained tốt, không cần finetune
        # Freeze → không store activations → memory giảm ~40%
        # → batch_size có thể tăng từ 2 lên 4-6
        frozen_count = 0
        if hasattr(model, 'input_transformers'):
            for param in model.input_transformers.led.encoder.parameters():
                param.requires_grad = False
                frozen_count += param.numel()
        logger.log(f"[OPT] Frozen LED encoder: {frozen_count/1e6:.1f}M params")

        # ── Optimizer với lr và weight_decay riêng từng nhóm ──────────────
        # LED (input_transformers): lr nhỏ, weight_decay vừa — đã pretrained
        # Diffusion layers: lr đầy đủ, weight_decay nhỏ — train từ đầu
        # Embeddings: weight_decay cao — tránh embedding drift (loss_tT tăng)
        embed_params = []
        diffusion_params = []
        led_other_params = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if 'shared.weight' in name or 'lm_head' in name or 'embed_tokens' in name:
                embed_params.append(p)
            elif any(k in name for k in ['time_embed', 'input_up_proj', 'LayerNorm',
                                          'output_down_proj']):
                diffusion_params.append(p)
            else:
                led_other_params.append(p)

        self.model_params  = [p for p in model.parameters() if p.requires_grad]
        self.master_params = self.model_params

        self._load_and_sync_parameters()
        if self.use_fp16:
            self._setup_fp16()

        self.opt = AdamW([
            # Embeddings: lr rất nhỏ + weight_decay cao → tránh norm explode
            {'params': embed_params,       'lr': self.lr * 0.05, 'weight_decay': 0.1},
            # LED encoder/decoder: lr nhỏ + weight_decay vừa
            {'params': led_other_params,   'lr': self.lr * 0.1,  'weight_decay': self.weight_decay},
            # Diffusion projection layers: lr đầy đủ
            {'params': diffusion_params,   'lr': self.lr,         'weight_decay': self.weight_decay * 0.1},
        ])

        if self.resume_step:
            self._load_optimizer_state()
            self.ema_params = [
                self._load_ema_parameters(rate) for rate in self.ema_rate
            ]
        else:
            self.ema_params = [
                copy.deepcopy(self.master_params) for _ in range(len(self.ema_rate))
            ]

        if torch.cuda.is_available():
            self.use_ddp = True
            self.ddp_model = DDP(
                self.model,
                device_ids=[dist_util.dev()],
                output_device=dist_util.dev(),
                broadcast_buffers=False,
                bucket_cap_mb=128,
                find_unused_parameters=True,
            )
        else:
            if dist.get_world_size() > 1:
                logger.warn(
                    "Distributed training requires CUDA. "
                    "Gradients will not be synchronized properly!"
                )
            self.use_ddp = False
            self.ddp_model = self.model

    def _load_and_sync_parameters(self):
        resume_checkpoint = find_resume_checkpoint() or self.resume_checkpoint

        if resume_checkpoint:
            self.resume_step = parse_resume_step_from_filename(resume_checkpoint)
            if dist.get_rank() == 0:
                logger.log(f"loading model from checkpoint: {resume_checkpoint}...")
                self.model.load_state_dict(
                    dist_util.load_state_dict(
                        resume_checkpoint, map_location=dist_util.dev()
                    )
                )

        dist_util.sync_params(self.model.parameters())

    def _load_ema_parameters(self, rate):
        ema_params = copy.deepcopy(self.master_params)

        main_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
        ema_checkpoint = find_ema_checkpoint(main_checkpoint, self.resume_step, rate)
        if ema_checkpoint:
            if dist.get_rank() == 0:
                logger.log(f"loading EMA from checkpoint: {ema_checkpoint}...")
                state_dict = dist_util.load_state_dict(
                    ema_checkpoint, map_location=dist_util.dev()
                )
                ema_params = self._state_dict_to_master_params(state_dict)

        dist_util.sync_params(ema_params)
        return ema_params

    def _load_optimizer_state(self):
        main_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
        opt_checkpoint = bf.join(
            bf.dirname(main_checkpoint), f"opt{self.resume_step:06}.pt"
        )
        if bf.exists(opt_checkpoint):
            logger.log(f"loading optimizer state from checkpoint: {opt_checkpoint}")
            state_dict = dist_util.load_state_dict(
                opt_checkpoint, map_location=dist_util.dev()
            )
            self.opt.load_state_dict(state_dict)

    def _setup_fp16(self):
        self.master_params = make_master_params(self.model_params)
        self.model.convert_to_fp16()

    def run_loop(self):
        while (
                not self.lr_anneal_steps
                or self.step + self.resume_step < self.lr_anneal_steps
        ):
            batch, cond = next(self.data)
            self.run_step(batch, cond)
            if self.step % self.log_interval == 0:
                logger.dumpkvs()
            if self.eval_data is not None and self.step % self.eval_interval == 1:
                batch_eval, cond_eval = next(self.eval_data)
                self.forward_only(batch_eval, cond_eval)
                print('eval on validation set')
                logger.dumpkvs()
            if self.step % self.save_interval == 0:
                self.save()
                if os.environ.get("DIFFUSION_TRAINING_TEST", "") and self.step > 0:
                    return
            self.step += 1

        if (self.step - 1) % self.save_interval != 0:
            self.save()

    def run_step(self, batch, cond):
        self.forward_backward(batch, cond)
        self._accum_step += 1

        if self._accum_step >= self.gradient_accum:
            # Scale gradient về đúng magnitude sau accumulation
            for p in self.model_params:
                if p.grad is not None:
                    p.grad.div_(self.gradient_accum)
            if self.use_fp16:
                self.optimize_fp16()
            else:
                self.optimize_normal()
            self._accum_step = 0

        self.log_step()

    def forward_only(self, batch, cond):

        batch_size = batch['input_ids'].shape[0]
        # input_ids_source, output_ids, input_ids_summary, heterograph_source, words_positions_source, sents_positions_source, docs_positions_source, heterograph_tgt, words_positions_tgt, sents_positions_tgt = batch
        # batch_size = input_ids_source.shape[0]
        # batch = {"input_ids": input_ids_source, 'decoder_input_ids': output_ids}

        with torch.no_grad():
            zero_grad(self.model_params)
            for i in range(0, batch_size, self.microbatch):
                # micro = {key: item[i : i + self.microbatch].to(dist_util.dev()) for key, item in batch.items()}

                micro = {}

                # micro['decoder_input_ids'] = torch.stack(batch['decoder_input_ids']
                micro['decoder_input_ids'] = batch['decoder_input_ids'].to(dist_util.dev())
                micro['decoder_input_ids2'] = batch['decoder_input_ids2'].to(dist_util.dev())
                micro['attention_mask'] = batch['attention_mask'].to(dist_util.dev())

                # micro['global_attention_mask'] = batch['global_attention_mask'].to(dist_util.dev())

                if cond == None:
                    micro_cond = None
                else:
                    micro_cond = {
                        k: v[i: i + self.microbatch].to(dist_util.dev())
                        for k, v in cond.items()
                    }
                last_batch = (i + self.microbatch) >= batch_size

                micro['input_ids'] = batch['input_ids'].to(dist_util.dev())
                micro_tmp = {key: item[i: i + self.microbatch] for key, item in micro.items()}
                micro = micro_tmp

                # input_ids_source = batch['input_ids'].to(dist_util.dev())
                # attention_mask = batch['attention_mask'].to(dist_util.dev())
                # decoder_input_ids = batch['decoder_input_ids'].to(dist_util.dev())
                # global_attention_mask_source = batch['global_attention_mask'].to(dist_util.dev())
                # outputs_source = self.model.input_transformers(
                #     input_ids_source,
                #     attention_mask=attention_mask,
                #     decoder_input_ids=decoder_input_ids,
                #     global_attention_mask=global_attention_mask_source,
                #     use_cache=False,
                # )
                #
                # input_ids_summary = batch['decoder_input_ids'].to(dist_util.dev())
                # labels = input_ids_summary.clone()
                # lm_logits = outputs_source.logits
                # lprobs = torch.nn.functional.log_softmax(lm_logits, dim=-1)
                # loss_ce, nll_loss = label_smoothed_nll_loss(
                #     lprobs,
                #     labels,
                #     0.1,
                #     ignore_index=1,
                # )

                t, weights = self.schedule_sampler.sample(micro['input_ids'].shape[0], dist_util.dev())
                compute_losses = functools.partial(
                    self.diffusion.training_losses,
                    self.ddp_model,
                    self.step,
                    t,
                    model_kwargs=micro,
                )
                losses, output = compute_losses()
                #with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                #    losses, output = compute_losses()

                log_loss_dict(
                    self.diffusion, t, {f"eval_{k}": v * weights for k, v in losses.items()}
                )
                # logger.logkvs({"loss_ce": loss_ce})

    def forward_backward(self, batch, cond):
        batch_size = batch['input_ids'].shape[0]

        # Zero grad chỉ khi bắt đầu accumulation cycle mới
        if self._accum_step == 0:
            zero_grad(self.model_params)

        for i in range(0, batch_size, self.microbatch):
            # micro = {key: torch.stack(item, dim=0).to(dist_util.dev()) for key, item in batch.items()}
            micro = {}

            # micro['decoder_input_ids'] = torch.stack(batch['decoder_input_ids']
            micro['decoder_input_ids'] = batch['decoder_input_ids'].to(dist_util.dev())
            micro['decoder_input_ids2'] = batch['decoder_input_ids2'].to(dist_util.dev())
            micro['attention_mask'] = batch['attention_mask'].to(dist_util.dev())

            # micro['global_attention_mask'] = batch['global_attention_mask'].to(dist_util.dev())

            if cond == None:
                micro_cond = None
            else:
                micro_cond = {
                    k: v[i: i + self.microbatch].to(dist_util.dev())
                    for k, v in cond.items()
                }

            last_batch = (i + self.microbatch) >= batch_size

            micro['input_ids'] = batch['input_ids'].to(dist_util.dev())
            # micro['self_conditions2'] = torch.zeros(batch_size, 256, 192)
            micro_tmp = {key: item[i: i + self.microbatch] for key, item in micro.items()}
            micro = micro_tmp

            # input_ids_source = batch['input_ids'].to(dist_util.dev())
            # attention_mask = batch['attention_mask'].to(dist_util.dev())
            # decoder_input_ids = batch['decoder_input_ids'].to(dist_util.dev())
            # global_attention_mask_source = batch['global_attention_mask'].to(dist_util.dev())
            # outputs_source = self.model.input_transformers(
            #     input_ids_source,
            #     attention_mask=attention_mask,
            #     decoder_input_ids=decoder_input_ids,
            #     global_attention_mask=global_attention_mask_source,
            #     use_cache=False,
            # )
            #
            # input_ids_summary = batch['decoder_input_ids'].to(dist_util.dev())
            # labels = input_ids_summary.clone()
            # lm_logits = outputs_source.logits
            # lprobs = torch.nn.functional.log_softmax(lm_logits, dim=-1)
            # loss_ce, nll_loss = label_smoothed_nll_loss(
            #     lprobs,
            #     labels,
            #     0.1,
            #     ignore_index=1,
            # )

            t, weights = self.schedule_sampler.sample(micro['input_ids'].shape[0], dist_util.dev())
            compute_losses = functools.partial(
                self.diffusion.training_losses,
                self.ddp_model,
                self.step,
                t,
                model_kwargs=micro,
            )
            losses, output = compute_losses()
            #with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            #    losses, output = compute_losses()

            if isinstance(self.schedule_sampler, LossAwareSampler):
                self.schedule_sampler.update_with_local_losses(
                    t, losses["loss"].detach()
                )

            loss = (losses["loss"] * weights).mean()
            log_loss_dict(
                self.diffusion, t, {k: v * weights for k, v in losses.items()}
            )
            # logger.logkvs({"loss_ce": loss_ce})

            if self.use_fp16:
                loss_scale = 2 ** self.lg_loss_scale
                (loss * loss_scale).backward()
            else:
                loss.backward()

    def optimize_fp16(self):
        if any(not torch.isfinite(p.grad).all() for p in self.model_params):
            self.lg_loss_scale -= 1
            logger.log(f"Found NaN, decreased lg_loss_scale to {self.lg_loss_scale}")
            return

        model_grads_to_master_grads(self.model_params, self.master_params)
        self.master_params[0].grad.mul_(1.0 / (2 ** self.lg_loss_scale))
        self._log_grad_norm()
        self._anneal_lr()
        self.opt.step()
        for rate, params in zip(self.ema_rate, self.ema_params):
            update_ema(params, self.master_params, rate=rate)
        master_params_to_model_params(self.model_params, self.master_params)
        self.lg_loss_scale += self.fp16_scale_growth

    def grad_clip(self):
        # print('doing gradient clipping')
        max_grad_norm = self.gradient_clipping  # 3.0
        if hasattr(self.opt, "clip_grad_norm"):
            # Some optimizers (like the sharded optimizer) have a specific way to do gradient clipping
            self.opt.clip_grad_norm(max_grad_norm)
        else:
            # Revert to normal clipping otherwise, handling Apex or full precision
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),  # amp.master_params(self.opt) if self.use_apex else
                max_grad_norm,
            )

    def optimize_normal(self):
        if self.gradient_clipping > 0:
            self.grad_clip()
        self._log_grad_norm()
        self._anneal_lr()
        self.opt.step()
        for rate, params in zip(self.ema_rate, self.ema_params):
            update_ema(params, self.master_params, rate=rate)

    def _log_grad_norm(self):
        sqsum = 0.0
        # for p in self.master_params:
        #    sqsum += (p.grad ** 2).sum().item()
        logger.logkv_mean("grad_norm", np.sqrt(sqsum))

    def _anneal_lr(self):
        if not self.lr_anneal_steps:
            return

        if self.warmup is not None and self.warmup > 0:
            warmup_frac = (self.step + self.resume_step) / self.warmup
            frac_done = (self.step + self.resume_step - self.warmup) / (self.lr_anneal_steps - self.warmup)

            lr = self.lr * min(1, warmup_frac) * min(1 - frac_done, 1)

        else:
            frac_done = (self.step + self.resume_step) / self.lr_anneal_steps
            lr = self.lr * (1 - frac_done)

        for param_group in self.opt.param_groups:
            param_group["lr"] = lr

    def log_step(self):
        logger.logkv("step", self.step + self.resume_step)
        logger.logkv("samples", (self.step + self.resume_step + 1) * self.global_batch)
        if self.use_fp16:
            logger.logkv("lg_loss_scale", self.lg_loss_scale)

    def save(self):
        def save_checkpoint(rate, params):
            state_dict = self._master_params_to_state_dict(params)
            if dist.get_rank() == 0:
                logger.log(f"saving model {rate}...")
                if not rate:
                    filename = f"model{(self.step + self.resume_step):06d}.pt"
                else:
                    filename = f"ema_{rate}_{(self.step + self.resume_step):06d}.pt"
                print('writing to', bf.join(get_blob_logdir(), filename))
                print('writing to', bf.join(self.checkpoint_path, filename))
                # with bf.BlobFile(bf.join(get_blob_logdir(), filename), "wb") as f:
                #     torch.save(state_dict, f)
                with bf.BlobFile(bf.join(self.checkpoint_path, filename), "wb") as f:  # DEBUG **
                    torch.save(state_dict, f)

        save_checkpoint(0, self.master_params)
        for rate, params in zip(self.ema_rate, self.ema_params):
            save_checkpoint(rate, params)

        dist.barrier()

    #def _master_params_to_state_dict(self, master_params):
    #    if self.use_fp16:
    #        master_params = unflatten_master_params(
    #            list(self.model.parameters()), master_params  # DEBUG **
    #        )
    #    state_dict = self.model.state_dict()
    #    for i, (name, _value) in enumerate(self.model.named_parameters()):
    #        assert name in state_dict
    #        state_dict[name] = master_params[i]
    #    return state_dict
    def _master_params_to_state_dict(self, master_params):
        if self.use_fp16:
            master_params = unflatten_master_params(
                    [p for p in self.model.parameters() if p.requires_grad],
                    master_params
                    )
        state_dict = self.model.state_dict()
        # Chỉ update trainable params — frozen params giữ nguyên từ state_dict
        trainable_names = [
            name for name, p in self.model.named_parameters()
            if p.requires_grad
            ]
        assert len(trainable_names) == len(master_params), \
                f"Mismatch: {len(trainable_names)} trainable vs {len(master_params)} master_params"
        for name, param in zip(trainable_names, master_params):
             state_dict[name] = param
        return state_dict

    #def _state_dict_to_master_params(self, state_dict):
    #    params = [state_dict[name] for name, _ in self.model.named_parameters()]
    #    if self.use_fp16:
    #        return make_master_params(params)
    #    else:
    #        return params
    def _state_dict_to_master_params(self, state_dict):
        # Chỉ lấy trainable params
        params = [
            state_dict[name] for name, p in self.model.named_parameters()
            if p.requires_grad
        ]
        if self.use_fp16:
            return make_master_params(params)
        else:
            return params

def parse_resume_step_from_filename(filename):
    """
    Parse filenames of the form path/to/modelNNNNNN.pt, where NNNNNN is the
    checkpoint's number of steps.
    """
    split = filename.split("model")
    if len(split) < 2:
        return 0
    split1 = split[-1].split(".")[0]
    try:
        return int(split1)
    except ValueError:
        return 0


def get_blob_logdir():
    return os.environ.get("DIFFUSION_BLOB_LOGDIR", logger.get_dir())


def find_resume_checkpoint():
    # On your infrastructure, you may want to override this to automatically
    # discover the latest checkpoint on your blob storage, etc.
    return None


def find_ema_checkpoint(main_checkpoint, step, rate):
    if main_checkpoint is None:
        return None
    filename = f"ema_{rate}_{(step):06d}.pt"
    path = bf.join(bf.dirname(main_checkpoint), filename)
    if bf.exists(path):
        return path
    return None


def log_loss_dict(diffusion, ts, losses):
    for key, values in losses.items():
        logger.logkv_mean(key, values.mean().item())
        # Log the quantiles (four quartiles, in particular).
        for sub_t, sub_loss in zip(ts.cpu().numpy(), values.detach().cpu().numpy()):
            quartile = int(4 * sub_t / diffusion.num_timesteps)
            logger.logkv_mean(f"{key}_q{quartile}", sub_loss)
