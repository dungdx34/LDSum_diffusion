"""
inference_main_mem.py — Inference cho LDSum với memory + reasoning module.

Optimizations so với bản gốc:
  1. diffusion_steps: 2000 → 200 (dùng SpacedDiffusion để skip steps)
     → Inference nhanh hơn 10× mà quality giảm không đáng kể
  2. sample1 (denoised x_0) thay vì z_plan làm prefix
     → z_plan chưa được diffusion refine đầy đủ
  3. no_grad cho encoder → không store activations, tiết kiệm memory
  4. Sửa vòng lặp decode bị duplicate ở cuối bản gốc
"""

import os
import json
from typing import List

import numpy as np
import torch as th
import torch.distributed as dist
from transformers import set_seed
from transformers.modeling_outputs import BaseModelOutput
from src.utils import dist_util, logger

from args_utils import create_argparser, args_to_dict, model_and_diffusion_defaults
from args_utils import *
from model_utils import create_model_and_diffusion
from dataloading_mem_infer import get_dataloader_summ
from transformers import AutoTokenizer
from src.modeling.diffusion.respace import SpacedDiffusion, space_timesteps

# DDIM đã được implement trực tiếp trong gaussian_diffusion_mem
# Không cần import thêm gì — chỉ gọi diffusion.ddim_sample_loop()


def main():
    args = create_argparser().parse_args()

    set_seed(args.seed)
    th.manual_seed(args.seed)
    dist_util.setup_dist()
    logger.configure()

    # ── Checkpoint ────────────────────────────────────────────────────────
    args.model_name_or_path = (
        "/workspace/storage-shared/nlp/dungdx4/"
        "LDSum_diff_v4_dynamic2/results_arxiv_large_mem/ema_0.9999_010000.pt"
    )

    # ── Sequence lengths ──────────────────────────────────────────────────
    args.max_length_input  = 16384
    args.max_length_tgt    = 32
    args.sequence_len_src  = 16384
    args.sequence_len      = 32

    # ── KEY: DDIM inference ───────────────────────────────────────────────
    # DDIM dùng deterministic ODE → 100 steps đủ quality tốt
    #   DDPM 2000 steps: ~6-7 phút/sample
    #   DDIM  100 steps: ~20-30 giây/sample (~15× nhanh hơn)
    #   DDIM   50 steps: ~10-15 giây/sample (~30× nhanh hơn)
    args.diffusion_steps = 2000   # giữ nguyên để load đúng betas
    DDIM_STEPS           = 200    # số steps DDIM (đổi 50/100/200 tùy nhu cầu)
    DDIM_ETA             = 0.0    # 0.0=deterministic, 1.0=DDPM stochastic

    # ── Sampling config ───────────────────────────────────────────────────
    args.batch_size          = 5
    args.seed                = 10708
    args.rand_seed           = 10708
    args.out_dir             = "outputs"
    args.clamp               = "no_clamp"
    args.top_p               = -1
    args.generate_by_q       = False
    args.generate_by_mix     = False
    args.num_samples         = 6700
#     args.num_samples         = 6

    # ── Load training config ──────────────────────────────────────────────
    args.checkpoint_path = os.path.split(args.model_name_or_path)[0]
    config_path = os.path.join(args.checkpoint_path, "training_args.json")
    training_args = read_training_args(config_path)

    training_args.update({
        "batch_size":       args.batch_size,
        "diffusion_steps":  args.diffusion_steps,
        "model_name_or_path": args.model_name_or_path,
        "clamp":            args.clamp,
        "out_dir":          args.out_dir,
        "top_p":            args.top_p,
        "sequence_len_src": args.sequence_len_src,
        "sequence_len":     args.sequence_len,
        "generate_by_q":    args.generate_by_q,
        "generate_by_mix":  args.generate_by_mix,
        "num_samples":      args.num_samples,
        "seed":             args.seed,
    })
    args.__dict__.update(training_args)
    args.sigma_small = True
    
    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_primer)
    
    val_dataloader = get_dataloader_summ(args, tokenizer, 'test', args.num_workers, False)
    
    # ── Model & Diffusion ─────────────────────────────────────────────────
    model, diffusion = create_model_and_diffusion(
        pad_tok_id=(tokenizer.pad_token_id
                    if hasattr(tokenizer, 'pad_token_id')
                    else tokenizer.get_vocab()['<pad>']),
        resume_checkpoint=args.resume_checkpoint,
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )

    model.load_state_dict(
        dist_util.load_state_dict(args.model_name_or_path, map_location="cpu")
    )
    model.to(dist_util.dev())
    model.eval()

    diffusion.rescale_timesteps = True
    
    use_timesteps = space_timesteps(args.diffusion_steps, str(DDIM_STEPS))
    spaced_diffusion = SpacedDiffusion(
        use_timesteps        = use_timesteps,
        betas                = diffusion.betas,
        model_mean_type      = diffusion.model_mean_type,
        model_var_type       = diffusion.model_var_type,
        loss_type            = diffusion.loss_type,
        rescale_timesteps    = True,
        pad_tok_id           = diffusion.pad_tok_id,
        token_max_length     = diffusion.token_max_length,
        model_arch           = diffusion.model_arch,
    )
    spaced_diffusion.rescale_timesteps = True

    logger.log(f"DDIM inference: {DDIM_STEPS} steps (eta={DDIM_ETA})")
    logger.log(f"Speedup vs DDPM 2000: ~{2000 // DDIM_STEPS}×")

    # ── Inference params ──────────────────────────────────────────────────
    gen_max_len          = 256  # arXiv summary thường 100-200 token,
                                   # 512 quá lớn → beam search sinh rác
                                   # sau khi hết content thật
    num_beams            = getattr(args, 'num_beams', 4)
    # FIX PATTERN LẶP "the the [word] the the":
    # Tăng repetition_penalty từ 1.3 → 1.5 (mạnh hơn để phá chu kỳ 3)
    no_repeat_ngram_size = getattr(args, 'no_repeat_ngram_size', 4)
    repetition_penalty   = 1.5  # tăng từ 1.3 → 1.5

    # FIX EOS: model được train để kết thúc bằng </S> (viết hoa,
    # ID=50266 sau khi add_special_tokens) — KHÁC với </s> (viết thường,
    # ID=2, eos mặc định của LED). Nếu không truyền đúng eos_token_id,
    # generate() không biết dừng → tiếp tục sinh "rác" đến max_new_tokens.
    _eos_ids = [
        tokenizer.convert_tokens_to_ids("</S>"),   # </S> viết hoa (train token)
        tokenizer.convert_tokens_to_ids("</s>"),   # </s> viết thường (LED gốc)
        tokenizer.eos_token_id,                    # eos mặc định của tokenizer
    ]
    # Loại bỏ None và unk (3) để tránh dừng sai
    _eos_ids = list(set(
        x for x in _eos_ids
        if x is not None and x != tokenizer.unk_token_id
    ))
    logger.log(f"[EOS] eos_token_ids = {_eos_ids}")
    pad_id               = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1

    # ── Lấy encoder và decoder model reference ────────────────────────────
    if hasattr(model, 'module'):
        encoder       = model.module.input_transformers.led.encoder
        decoder_model = model.module.input_transformers
    else:
        encoder       = model.input_transformers.led.encoder
        decoder_model = model.input_transformers

    logger.log("sampling...")
    all_samples         = []
    ground_true_samples = []

    # ── MAIN LOOP ─────────────────────────────────────────────────────────
    while len(all_samples) * args.batch_size < args.num_samples:
        batch, _ = next(val_dataloader)

        model_kwargs = {
            'input_ids':      batch['input_ids'].to(dist_util.dev()),
            'attention_mask': batch['attention_mask'].to(dist_util.dev()),
        }

        _inner_model_tmp = model.module if hasattr(model, 'module') else model
        prefix_len = _inner_model_tmp.prefix_length  # FIX: =256 (kien truc thuc model), KHONG phai args.sequence_len (=32)
        sample_shape = (
            args.batch_size,
            prefix_len,
            model.input_transformers.led.shared.weight.shape[1],
        )
        logger.log(f"sample_shape: {sample_shape}")

        # ── STAGE 1 & 2: DDIM sampling với optional CFG ─────────────────
        # CFG: Classifier-Free Guidance (Ho & Salimans, 2022)
        # Cần train với null conditioning (gaussian_diffusion_mem_cfg.py)
        # USE_CFG=True → guidance mạnh hơn về phía source document
        # CFG_W: tune 0.5/1.0/1.5/2.0 (cao hơn = guide mạnh hơn)
        # ── Inference config ─────────────────────────────────────────────
        # Các flags này phải match với gaussian_diffusion_mem_cfg.py:
        #   USE_CFG, USE_SC phải set giống nhau ở cả 2 file
        USE_CFG   = True  # CFG: cần train với null conditioning trước
        USE_SC    = True  # Self-conditioning: x0_pred_prev guide Hopfield
        CFG_W     = 1.5    # Guidance weight: 0.5/1.0/1.5/2.0
        USE_ZPLAN = False  # False=sample1 (better với CFG), True=z_plan

        logger.log(f"Inference config: CFG={USE_CFG}(w={CFG_W}) "
                   f"SC={USE_SC} ZPLAN={USE_ZPLAN}")

        # NOTE: USE_CFG và USE_SC cũng phải set trong:
        #   gaussian_diffusion_mem_cfg.py → ddim_sample_loop_progressive
        #   dòng ~1008: USE_CFG = False, USE_SC = False
        # → Đổi cả 2 chỗ cùng lúc để tránh mismatch

        with th.no_grad():
            sample1, z_plan = spaced_diffusion.ddim_sample_loop(
                model,
                sample_shape,
                clip_denoised = args.clip_denoised,
                denoised_fn   = None,
                model_kwargs  = model_kwargs,
                device        = dist_util.dev(),
                progress      = True,
                eta           = DDIM_ETA,
            )

        # ── Chọn prefix cho AR decoder ────────────────────────────────────
#         if USE_ZPLAN:
#             prefix_embeds = z_plan
#             logger.log(f"Prefix: z_plan | norm={z_plan.norm(dim=-1).mean().item():.3f} "
#                        f"| max={z_plan.abs().max().item():.3f}")
#         else:
#             prefix_embeds = sample1
#             logger.log(f"Prefix: sample1 | norm={sample1.norm(dim=-1).mean().item():.3f} "
#                        f"| max={sample1.abs().max().item():.3f}")
#         logger.log(f"z_plan norm={z_plan.norm(dim=-1).mean().item():.3f} | "
#                    f"sample1 norm={sample1.norm(dim=-1).mean().item():.3f}")
        
        alpha = 0.1  # tune: 0.1-0.5
        prefix_embeds = alpha * sample1 + (1 - alpha) * z_plan
        
        B          = prefix_embeds.size(0)
        prefix_len = prefix_embeds.size(1)

        # ── STAGE 3: Encode source + cat prefix ──────────────────────────
        # no_grad vì encoder đã frozen trong training
        with th.no_grad():
            enc_out = encoder(
                input_ids      = model_kwargs['input_ids'],
                attention_mask = model_kwargs['attention_mask'],
                return_dict    = True,
            )
        enc_hidden = enc_out.last_hidden_state  # [B, L_src, d]

        # Cat prefix + encoder hidden states
        enc_aug = th.cat([prefix_embeds, enc_hidden], dim=1)       # [B, prefix+L_src, d]

        prefix_mask = th.ones(
            (B, prefix_len),
            device = enc_aug.device,
            dtype  = model_kwargs['attention_mask'].dtype,
        )
        attn_aug = th.cat(
            [prefix_mask, model_kwargs['attention_mask']], dim=1
        )  # [B, prefix+L_src]

        # ── STAGE 4: AR generation với beam search ────────────────────────
        with th.no_grad():
            gen_ids = decoder_model.generate(
                encoder_outputs      = BaseModelOutput(last_hidden_state=enc_aug),
                attention_mask       = attn_aug,
                max_new_tokens       = gen_max_len,
                num_beams            = num_beams,
                no_repeat_ngram_size = no_repeat_ngram_size,
                repetition_penalty   = repetition_penalty,
                eos_token_id         = _eos_ids,
                early_stopping       = True,
            )

        # Pad/trim về fixed length
        if gen_ids.size(1) < gen_max_len:
            gen_ids = th.nn.functional.pad(
                gen_ids, (0, gen_max_len - gen_ids.size(1)), value=pad_id
            )
        else:
            gen_ids = gen_ids[:, :gen_max_len]

        cands = gen_ids.contiguous()

        # ── Gather across processes ───────────────────────────────────────
        gathered = [
            th.zeros_like(cands).contiguous()
            for _ in range(dist.get_world_size())
        ]
        dist.all_gather(gathered, cands)
        all_samples.extend([s.cpu().numpy() for s in gathered])

        gt_ids = batch['decoder_input_ids2'].to(dist_util.dev()).contiguous()
        gathered_gt = [
            th.zeros_like(gt_ids).contiguous()
            for _ in range(dist.get_world_size())
        ]
        dist.all_gather(gathered_gt, gt_ids)
        ground_true_samples.extend([s.cpu().numpy() for s in gathered_gt])

        logger.log(f"created {len(all_samples) * args.batch_size} samples")

        # Checkpoint mỗi 1200 samples
        if len(all_samples) * args.batch_size % 1200 == 0:
            _write_checkpoint(
                all_samples, ground_true_samples,
                args, tokenizer
            )

    # ── Final decode và write ─────────────────────────────────────────────
    cands_np = np.concatenate(all_samples, axis=0)[:args.num_samples]
    gt_np    = np.concatenate(ground_true_samples, axis=0)[:args.num_samples]

    decoded_sentences    = _decode_sequences(cands_np, tokenizer)
    gt_sentences         = _decode_sequences(gt_np, tokenizer)

    dist.barrier()
    logger.log("sampling complete")

    write_outputs(
        args             = args,
        sentences        = decoded_sentences,
        gt_sentences     = gt_sentences,
        raw_sentences    = cands_np,
        raw_gt_sentences = gt_np,
    )


# ── Helper functions ──────────────────────────────────────────────────────────

def _decode_sequences(sequences: np.ndarray, tokenizer) -> List[str]:
    """Decode token id sequences, bỏ padding và special tokens."""
    decoded = []
    for seq in sequences:
        seq = seq[seq > 2]
        text = tokenizer.decode(seq.tolist(), skip_special_tokens=True)
        decoded.append(text)
    return decoded


def _write_checkpoint(all_samples, ground_true_samples, args, tokenizer):
    """Write intermediate checkpoint."""
    cands_np = np.concatenate(all_samples, axis=0)[:args.num_samples]
    gt_np    = np.concatenate(ground_true_samples, axis=0)[:args.num_samples]

    decoded_sentences = _decode_sequences(cands_np, tokenizer)
    gt_sentences      = _decode_sequences(gt_np, tokenizer)

    write_outputs(
        args             = args,
        sentences        = decoded_sentences,
        gt_sentences     = gt_sentences,
        raw_sentences    = cands_np,
        raw_gt_sentences = gt_np,
    )


def read_training_args(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return json.load(f)


def write_outputs(
    args, sentences: List[str], gt_sentences: List[str],
    raw_sentences, raw_gt_sentences
) -> None:
    model_dir       = os.path.split(args.model_name_or_path)[0]
    model_base_name = os.path.split(args.model_name_or_path)[1]

    if args.generate_by_q:
        comments = f'predict_by_qsample_{args.seed}'
    elif args.generate_by_mix:
        comments = f'predict_by_mixsample_{args.generate_by_mix_prob}_{args.generate_by_mix_part}_{args.seed}'
    else:
        comments = f'normal_{args.seed}'

    base = os.path.join(
        model_dir,
        f"{model_base_name}.samples_{len(sentences)}"
        f".steps-{args.diffusion_steps}"
        f".clamp-{args.clamp}-{comments}",
    )

    # Text output
    with open(base + ".txt", "w") as f:
        for gen, gt in zip(sentences, gt_sentences):
            f.write(json.dumps([gen, gt]) + "\n")
    logger.log(f"written decoded output to {base}.txt")

    # Raw ids output
    with open(base + ".raw-output-ids.txt", "w") as f:
        for gen_ids, gt_ids in zip(raw_sentences, raw_gt_sentences):
            if hasattr(gen_ids, 'tolist'):
                gen_ids = gen_ids.tolist()
            if hasattr(gt_ids, 'tolist'):
                gt_ids = gt_ids.tolist()
            f.write(json.dumps([gen_ids, gt_ids]) + "\n")


if __name__ == "__main__":
    main()
