"""
Train a diffusion model on images.
"""

import json, os
import pathlib
import pprint
import sys
from transformers import set_seed
import os

from src.utils import dist_util, logger
from src.modeling.diffusion.resample import create_named_schedule_sampler
from model_utils import create_model_and_diffusion
from trainer import Trainer
import dataloader_utils
from args_utils import create_argparser, args_to_dict, model_and_diffusion_defaults
from dataloading_mem_infer import get_dataloader_summ
from transformers import AutoTokenizer

# sys.path.append("/workspace/LDSum_diff_v3/")

def main():
    args = create_argparser().parse_args()
    dist_util.setup_dist()

    args.checkpoint_path = "/workspace/LDSum_diff_v2/results"

    logger.configure(dir=os.path.join(args.checkpoint_path, 'logger/'))
    set_seed(args.seed)
    print(f'set seed {args.seed + int(os.environ["RANK"])}')

    logger.log("creating data loader")
    pathlib.Path(args.checkpoint_path).mkdir(parents=True, exist_ok=True)

    # args.pretrained_primer = "/workspace/LDSum_diff_v2/longformer-base-4096"
    args.pretrained_primer = "/workspace/led-large-16384"
    # args.pretrained_primer = "/workspace/led-base-16384"

    args.data_path = "/workspace/LDSum_diff_v2.1/dataset/"
    args.dataset_name = "pubmed-dataset"

    args.max_length_input = 16384
    args.sequence_len_src = 16384

    # args.max_length_input = 8192
    # args.sequence_len_src = 8192

    args.max_length_tgt = 512
    args.sequence_len = 512

    args.mask_num = 0
    args.batch_size = 2
    args.microbatch = 2
    args.num_workers = 2
    args.in_channel = 768
    args.out_channel = 768
    args.schedule_update_stride = 10000
    args.use_fp16 = False
    args.lr_anneal_steps = 1000000
    args.warmup = 10000
    args.num_channels = 2048
    args.num_heads = 8
    args.decoder_layers = 6
    args.loss_update_granu = 20
    args.diffusion_steps = 2000
    args.noise_schedule = "sqrt"
    args.freeze_embeddings = False
    args.with_sent_sep = True
    args.seed = 10708
    args.rand_seed = 42

    args.init_pretrained = True

    args.save_interval = args.warmup
    # args.save_interval = 5000

    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_primer)

    train_dataloader = get_dataloader_summ(args, tokenizer, 'train', args.num_workers, True)
    val_dataloader = get_dataloader_summ(args, tokenizer, 'val', args.num_workers, False)

    args.vocab_size = tokenizer.vocab_size

    logger.log("creating model and diffusion...", args.checkpoint_path)
    model, diffusion = create_model_and_diffusion(
        pad_tok_id=tokenizer.pad_token_id if hasattr(tokenizer, 'pad_token_id') else tokenizer.get_vocab()['<pad>'],
        resume_checkpoint=args.checkpoint_path,
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    model.to(dist_util.dev())

    print(model)

    pytorch_total_params = sum(p.numel() for p in model.parameters())

    logger.log(f"the parameter count is {pytorch_total_params}")
    schedule_sampler = create_named_schedule_sampler(args.schedule_sampler, diffusion)

    logger.log(f"saving the hyperparameters to {args.checkpoint_path}/training_args.json")
    with open(f"{args.checkpoint_path}/training_args.json", "w") as f:
        json.dump(args.__dict__, f, indent=2)

    logger.log("training...")
    Trainer(
        model=model,
        diffusion=diffusion,
        data=train_dataloader,
        batch_size=args.batch_size,
        microbatch=args.microbatch,
        lr=args.lr,
        ema_rate=args.ema_rate,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        resume_checkpoint=args.resume_checkpoint,
        use_fp16=args.use_fp16,
        fp16_scale_growth=args.fp16_scale_growth,
        schedule_sampler=schedule_sampler,
        weight_decay=args.weight_decay,
        lr_anneal_steps=args.lr_anneal_steps,
        checkpoint_path=args.checkpoint_path,
        gradient_clipping=args.gradient_clipping,
        eval_data=val_dataloader,
        eval_interval=args.eval_interval,
        warmup=args.warmup,
    ).run_loop()


def make_tensorboard_name_from_args(args):
    keys_to_add = ["batch_size", "lr", "num_heads", "lr_anneal_steps", "config_name", "seed", "in_channel"]
    name = ""
    for key in keys_to_add:
        name += f"{key}={getattr(args, key)}_"
    return name


if __name__ == "__main__":
    main()
