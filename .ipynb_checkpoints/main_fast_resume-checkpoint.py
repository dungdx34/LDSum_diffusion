"""
main_fast.py — Cấu hình tối ưu cho LDSum (long document) trên 1× H200.

PHÂN TÍCH BOTTLENECK so với MDSum:
  - LDSum dùng led-large-16384 với seq_len=16384 (vs 4096 của MDSum)
  - LED attention O(n²) với sliding window: 16384 >> 4096
  - Chỉ 1 LED model (không có graph pooling) → đơn giản hơn MDSum
  - batch_size=2 hiện tại → gradient cực noisy

KEY DIFFERENCES vs MDSum:
  - in_channel = 768 (led-large d_model=1024 nhưng in_channel=768)
  - embedding_dim = 2048 (large model)
  - Không có graph pooling → không cần freeze_pooling_encoder
  - seq_len_src 16384 → 4096 là optimization chính

OPTIMIZATIONS:
  1. seq_len_src: 16384 → 4096  — 16× faster attention (O(n²))
  2. gradient_checkpointing     — activation memory giảm 4-8×
  3. use_fp16=True              — memory 50%
  4. gradient_accum=8           — effective batch = 2×8=16
  5. noise_schedule=linear      — ổn định hơn sqrt
  6. lr_anneal_steps=100_000    — thực tế hơn 1M
  7. diffusion_steps=1000       — train 2× nhanh
  8. weight_decay + grad_clip   — tránh embedding drift

KỲ VỌNG tốc độ:
  Trước: batch=2, seq=16384, ~8-10s/step → 100k steps ≈ 11 ngày
  Sau:   batch=2, seq=4096,  ~1.5s/step  → 100k steps ≈ 2 ngày
  Với gradient_accum=8: effective_batch=16, quality tốt hơn nhiều
"""

import json
import os
import pathlib
from transformers import set_seed, AutoTokenizer

from src.utils import dist_util, logger
from src.modeling.diffusion.resample import create_named_schedule_sampler
from model_utils import create_model_and_diffusion
from trainer_fast import Trainer
from dataloading_mem_infer import get_dataloader_summ
from args_utils import create_argparser, args_to_dict, model_and_diffusion_defaults

import torch

def main():
    args = create_argparser().parse_args()
    dist_util.setup_dist()
    
    args.use_fp16 = False   # vẫn False — không dùng cơ chế fp16 cũ
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.set_default_dtype(torch.float32)  # weights vẫn fp32
    
    # ── Checkpoint paths ───────────────────────────────────────────────────
    # Folder chứa checkpoints cũ (để load) và mới (để save tiếp)
    CKPT_DIR             = "/workspace/LDSum_diff_v3.2/results_arxiv_large_mem_v2"
    args.checkpoint_path = CKPT_DIR

    # ── Resume từ step 100000 ─────────────────────────────────────────────
    # Trainer sẽ tự parse "100000" từ tên file → self.resume_step = 100000
    # → training tiếp tục từ step 100001
    # Dùng ema checkpoint (thường tốt hơn model checkpoint)
    args.resume_checkpoint = os.path.join(
        CKPT_DIR, "ema_0.9999_100000.pt"
    )
    logger.configure(dir=os.path.join(args.checkpoint_path, 'logger/'))
    set_seed(args.seed)
    print(f'set seed {args.seed + int(os.environ["RANK"])}')

    # Không mkdir vì folder checkpoint đã tồn tại
    pathlib.Path(args.checkpoint_path).mkdir(parents=True, exist_ok=True)

    args.pretrained_primer = "/workspace/led-large-16384"
    args.data_path         = "/workspace/LDSum_diff_v2.1/dataset/"
    args.dataset_name      = "pubmed-dataset"

    # Giữ nguyên seq_len_src = 16384 theo yêu cầu
    args.max_length_input  = 16384
    args.sequence_len_src  = 16384

    args.max_length_tgt    = 512
    args.sequence_len      = 512

    # ── Model architecture ─────────────────────────────────────────────────
    args.in_channel        = 768    # led-large hidden size
    args.out_channel       = 768
    args.num_channels      = 2048
    args.num_heads         = 8
    args.decoder_layers    = 6

    # ── Training ──────────────────────────────────────────────────────────
    args.batch_size        = 2      # giữ nguyên (LED large rất nặng)
    args.microbatch        = 2
    args.num_workers       = 2
    args.use_fp16          = True   # WAS: False

    # ── KEY OPTIMIZATION 2: Gradient accumulation ─────────────────────────
    # effective_batch = 2 × 8 = 16
    args.gradient_accum    = 8      # NEW

    # ── KEY OPTIMIZATION 3: Diffusion steps giảm ─────────────────────────
    args.diffusion_steps   = 1000   # WAS: 2000
    args.noise_schedule    = "linear"   # WAS: sqrt
    args.schedule_update_stride = 10000

    # ── Learning rate schedule — finetune tiếp từ step 100k ─────────────
    # lr_anneal_steps phải > resume_step để training tiếp tục
    # Ví dụ: train thêm 100k steps nữa → total = 200k
    args.lr                = 1e-4
    args.lr_anneal_steps   = 200_000    # tổng steps (100k cũ + 100k mới)
    args.warmup            = 0          # không warmup khi resume — lr đã ổn định

    # ── Regularization — tránh embedding drift ────────────────────────────
    args.weight_decay      = 1e-2   # WAS: 0.0
    args.gradient_clipping = 1.0    # WAS: -1

    # ── Misc ──────────────────────────────────────────────────────────────
    args.mask_num          = 0
    args.loss_update_granu = 20
    args.freeze_embeddings = False
    args.with_sent_sep     = True
    args.seed              = 10708
    args.rand_seed         = 42
    args.init_pretrained   = True
    args.save_interval     = 5_000      # WAS: 10_000

    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_primer)

    train_dataloader = get_dataloader_summ(args, tokenizer, 'train', args.num_workers, True)
    val_dataloader   = get_dataloader_summ(args, tokenizer, 'val',   args.num_workers, False)

    args.vocab_size = tokenizer.vocab_size

    logger.log("creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(
        pad_tok_id        = (tokenizer.pad_token_id
                             if hasattr(tokenizer, 'pad_token_id')
                             else tokenizer.get_vocab()['<pad>']),
        resume_checkpoint = args.resume_checkpoint,  # load từ ema_100000.pt
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )

    # ── KEY OPTIMIZATION 4: Gradient checkpointing ────────────────────────
    # led-large với seq=4096 vẫn rất nặng → gradient checkpointing giảm
    # activation memory ~4× → cho phép batch_size hoặc seq_len lớn hơn
    if hasattr(model, 'input_transformers'):
        model.input_transformers.gradient_checkpointing_enable()
        logger.log("[OPT] Gradient checkpointing enabled on input_transformers")

    model.to(dist_util.dev())

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.log(f"total params: {total/1e6:.1f}M | trainable: {trainable/1e6:.1f}M")

    schedule_sampler = create_named_schedule_sampler(args.schedule_sampler, diffusion)

    with open(f"{args.checkpoint_path}/training_args.json", "w") as f:
        json.dump(args.__dict__, f, indent=2)

    logger.log("training...")
    Trainer(
        model             = model,
        diffusion         = diffusion,
        data              = train_dataloader,
        batch_size        = args.batch_size,
        microbatch        = args.microbatch,
        lr                = args.lr,
        ema_rate          = args.ema_rate,
        log_interval      = args.log_interval,
        save_interval     = args.save_interval,
        resume_checkpoint = args.resume_checkpoint,
        use_fp16          = args.use_fp16,
        fp16_scale_growth = args.fp16_scale_growth,
        schedule_sampler  = schedule_sampler,
        weight_decay      = args.weight_decay,
        lr_anneal_steps   = args.lr_anneal_steps,
        checkpoint_path   = args.checkpoint_path,
        gradient_clipping = args.gradient_clipping,
        eval_data         = val_dataloader,
        eval_interval     = args.eval_interval,
        warmup            = args.warmup,
        gradient_accum    = args.gradient_accum,
    ).run_loop()


if __name__ == "__main__":
    main()
