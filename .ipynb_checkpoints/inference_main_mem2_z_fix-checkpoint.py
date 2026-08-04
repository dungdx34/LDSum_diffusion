"""
Generate a large batch of image samples from a model and save them as a large
numpy array. This can be used to produce samples for FID evaluation.
"""
import os, json
from typing import List
import numpy as np
import torch as th
import torch.distributed as dist
from transformers import set_seed
from transformers.modeling_outputs import BaseModelOutput
from src.utils import dist_util, logger

from args_utils import *
from model_utils import create_model_and_diffusion
from args_utils import create_argparser, args_to_dict, model_and_diffusion_defaults
from mpi4py import MPI

from dataloading_mem_infer import get_dataloader_summ, SummarizationDataset, collate_fn
from torch.utils.data import DataLoader, DistributedSampler
from datasets import load_dataset
import random
from transformers import AutoTokenizer

import torch

def main():
    args = create_argparser().parse_args()

    set_seed(args.seed)
    th.manual_seed(args.seed)
    print(args.seed)
    dist_util.setup_dist()
    logger.configure()

    args.model_name_or_path = "/workspace/storage-shared/nlp/dungdx4/LDSum_diff_v4/results_arxiv_large_mem_xstart/ema_0.9999_005000.pt"

    args.max_length_input = 16384
    args.max_length_tgt = 32
    args.sequence_len_src = 16384
    args.sequence_len = 32

    args.diffusion_steps = 2000
    args.batch_size = 6
    args.seed = 10708
    args.rand_seed = 10708
    args.out_dir = "outputs"
    args.clamp = "no_clamp"
    args.top_p = -1
    args.generate_by_q = False
    args.generate_by_mix = False
    args.num_samples = 6700

    # load configurations.
    # training_args.json nằm ở thư mục cha của decoder_ft/
    # nếu model_name_or_path là .../decoder_ft/xxx.pt thì cần lên 1 cấp
    _ckpt_dir = os.path.split(args.model_name_or_path)[0]
    if "decoder_ft" in _ckpt_dir:
        args.checkpoint_path = os.path.dirname(_ckpt_dir)  # lên 1 cấp
    else:
        args.checkpoint_path = _ckpt_dir

    config_path = os.path.join(args.checkpoint_path, "training_args.json")
    training_args = read_training_args(config_path)
    training_args["batch_size"] = args.batch_size
    training_args["diffusion_steps"] = args.diffusion_steps
    training_args['model_name_or_path'] = args.model_name_or_path
    training_args["clamp"] = args.clamp
    training_args['out_dir'] = args.out_dir
    training_args['top_p'] = args.top_p
    training_args['sequence_len_src'] = args.sequence_len_src
    training_args['sequence_len'] = args.sequence_len
    training_args['generate_by_q'] = args.generate_by_q
    training_args['generate_by_mix'] = args.generate_by_mix
    training_args['num_samples'] = args.num_samples
    training_args['seed'] = args.seed

    args.__dict__.update(training_args)
    args.sigma_small = True

    # logger.info(f"Init pretrained = {args.init_pretrained}")
    # logger.info(f"Freeze embeddings = {args.freeze_embeddings}")
    # logger.info(f"Use pretrained embeddings = {args.use_pretrained_embeddings}")
    # logger.info(f"Use pretrained embeddings = {args.use_pretrained_tokenizer}")

    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_primer)

    # ── Distributed dataloader — mỗi GPU xử lý subset riêng ────────────
    # get_dataloader_summ là generator → không có .dataset
    # Build SummarizationDataset trực tiếp rồi wrap với DistributedSampler
    random.seed(args.rand_seed)
    dataset_all = load_dataset(
        'json',
        data_files=args.data_path + '%s/%s.txt' % (args.dataset_name, 'test'),
        split='all'
    )
    val_dataset = SummarizationDataset(
        dataset      = dataset_all,
        dataset_name = args.dataset_name,
        with_sent_sep = args.with_sent_sep,
        tokenizer    = tokenizer,
        max_input_len  = args.max_length_input,
        max_output_len = args.max_length_tgt,
        mask_num     = args.mask_num,
        dataset_type = 'test',
    )

    distributed_sampler = DistributedSampler(
        val_dataset,
        num_replicas = dist.get_world_size(),
        rank         = dist.get_rank(),
        shuffle      = False,
    )
    val_dataloader_dist = DataLoader(
        val_dataset,
        batch_size  = args.batch_size,
        sampler     = distributed_sampler,
        num_workers = args.num_workers,
        collate_fn  = collate_fn,
        pin_memory  = True,
    )
    val_dataloader = iter(val_dataloader_dist)
    n_per_gpu = len(val_dataset) // dist.get_world_size()
    logger.log(f"GPU {dist.get_rank()}/{dist.get_world_size()}: "
               f"{n_per_gpu} samples / {len(val_dataloader_dist)} batches")

    model, diffusion = create_model_and_diffusion(
        pad_tok_id=tokenizer.pad_token_id if hasattr(tokenizer, 'pad_token_id') else tokenizer.get_vocab()['<pad>'],
        resume_checkpoint=args.resume_checkpoint, **args_to_dict(args, model_and_diffusion_defaults().keys())
    )

    model.load_state_dict(dist_util.load_state_dict(args.model_name_or_path, map_location="cpu"))
    model.eval()

    pytorch_total_params = sum(p.numel() for p in model.parameters())
    logger.log(f"the parameter count is {pytorch_total_params}")

    diffusion.rescale_timesteps = True

    model.to(dist_util.dev())
    model.eval()  # DEBUG

    logger.log("sampling...")
    logger.log(f"Clamping is set to {args.clamp}")
    all_samples = []
    ground_true_samples = []

    # IMPORTANT: Use the SAME encoder as during training
    # During training you used: model.model.module.input_transformers.encoder
    # So use the same here (without .module if not in DDP wrapper during inference)
    if hasattr(model, 'module'):
        encoder = model.module.input_transformers.led.encoder
        decoder_model = model.module.input_transformers
    else:
        encoder = model.input_transformers.led.encoder
        decoder_model = model.input_transformers

    # Autoregressive decoding with beam search
    # gen_max_len = getattr(args, 'gen_max_len', args.sequence_len)
    gen_max_len = 512
    num_beams = getattr(args, 'num_beams', 4)
    no_repeat_ngram_size = getattr(args, 'no_repeat_ngram_size', 3)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1

    # n_batches = số batches mà MỖI GPU cần xử lý
    # DistributedSampler đã chia data → dùng len(DataLoader) trực tiếp
    n_batches = len(val_dataloader_dist)
    logger.log(f"n_batches per GPU: {n_batches} "
               f"(total samples ≈ {n_batches * args.batch_size * dist.get_world_size()})")
    _batch_idx = 0
    n_batches = 1
    while _batch_idx < n_batches:
        _batch_idx += 1
        try:
            batch, _ = next(val_dataloader)
        except StopIteration:
            break

        model_kwargs = {}
        model_kwargs['input_ids'] = batch['input_ids'].to(dist_util.dev())
        model_kwargs['attention_mask'] = batch['attention_mask'].to(dist_util.dev())
        # model_kwargs['global_attention_mask'] = batch['global_attention_mask'].to(dist_util.dev())  # if needed

        # prefix_len = getattr(args, 'prefix_len', 128)  # Use 128 as you specified
        prefix_len = 256
        sample_shape = (args.batch_size, prefix_len, model.input_transformers.led.shared.weight.shape[1])
        print('sample_shape', sample_shape)

        # ========================================================================
        # STAGE 1: LẤY z_plan TRỰC TIẾP TỪ forward_encoder (KHÔNG CẦN DIFFUSION)
        # z_plan = reasoning_module(enc_hid, M_k_reason) chỉ phụ thuộc source doc,
        # không phụ thuộc x_t hay timestep → bỏ hoàn toàn diffusion loop
        # Speedup: ~20x so với chạy 2000 DDPM steps
        # ========================================================================
        _inner = model.module if hasattr(model, 'module') else model

        with torch.no_grad():
            # Dùng B từ input_ids thực tế thay vì args.batch_size
            # tránh mismatch khi args.batch_size bị override bởi training_args
            B_actual = model_kwargs['input_ids'].size(0)
            actual_shape = (B_actual, sample_shape[1], sample_shape[2])

            dummy_noise = th.zeros(*actual_shape, device=dist_util.dev())
            t_init = th.zeros(B_actual, dtype=th.long, device=dist_util.dev())

            encoder_hidden_states, z_plan = _inner.forward_encoder(
                decoder_inputs_embeds = dummy_noise,
                timesteps             = t_init,
                input_ids             = model_kwargs['input_ids'],
                attention_mask        = model_kwargs['attention_mask'],
            )

        # ========================================================================
        # STAGE 2: AUTOREGRESSIVE DECODING
        # prefix_embeds = z_plan — consistent với training (Option 2 trong training_losses)
        # ========================================================================
        prefix_embeds = z_plan

        B = prefix_embeds.size(0)
        prefix_len = prefix_embeds.size(1)

        # Encode source document using the SAME encoder as training
        with torch.no_grad():
            enc_out = encoder(
                input_ids=model_kwargs['input_ids'],
                attention_mask=model_kwargs['attention_mask'],
                # global_attention_mask=model_kwargs.get('global_attention_mask'),  # if using LED
                return_dict=True
            )
        enc_hidden = enc_out.last_hidden_state  # [B, L_source, hidden_dim]

        # Augment encoder hidden states with diffusion-generated prefix
        enc_aug = th.cat([prefix_embeds, enc_hidden], dim=1)  # [B, prefix_len + L_source, hidden_dim]

        # Create attention mask for augmented sequence
        prefix_mask = th.ones((B, prefix_len), device=enc_aug.device, dtype=model_kwargs['attention_mask'].dtype)
        attn_aug = th.cat([prefix_mask, model_kwargs['attention_mask']], dim=1)  # [B, prefix_len + L_source]

        with torch.no_grad():
            gen_ids = decoder_model.generate(
                encoder_outputs=BaseModelOutput(last_hidden_state=enc_aug),
                attention_mask=attn_aug,
                max_new_tokens=gen_max_len,
                num_beams=num_beams,
                no_repeat_ngram_size=no_repeat_ngram_size,
                early_stopping=True,
            )

        # Pad/trim to fixed length for distributed all_gather
        if gen_ids.size(1) < gen_max_len:
            gen_ids = th.nn.functional.pad(gen_ids, (0, gen_max_len - gen_ids.size(1)), value=pad_id)
        else:
            gen_ids = gen_ids[:, :gen_max_len]

        cands = gen_ids  # [B, gen_max_len]
        cands = cands.contiguous()

        # ── All-gather đúng cách — mỗi GPU đã xử lý subset riêng ──────────
        # Vì DistributedSampler đảm bảo mỗi GPU có batch khác nhau
        # → all_gather gom output của các GPU lại = toàn bộ dataset, không duplicate
        gathered_samples = [th.zeros_like(cands).contiguous()
                            for _ in range(dist.get_world_size())]
        dist.all_gather(gathered_samples, cands)
        if dist.get_rank() == 0:
            all_samples.extend([s.cpu().numpy() for s in gathered_samples])

        gt_ids = batch['decoder_input_ids2'].to(dist_util.dev()).contiguous()
        gathered_gt = [th.zeros_like(gt_ids).contiguous()
                       for _ in range(dist.get_world_size())]
        dist.all_gather(gathered_gt, gt_ids)
        if dist.get_rank() == 0:
            ground_true_samples.extend([s.cpu().numpy() for s in gathered_gt])

        logger.log(f"created {len(all_samples) * args.batch_size} samples")
        
        del model_kwargs, z_plan, prefix_embeds, dummy_noise, encoder_hidden_states
        del enc_out, enc_hidden, enc_aug, attn_aug, prefix_mask
        del gen_ids, cands, gathered_samples, gathered_gt, gt_ids
        th.cuda.empty_cache()
        
        # Checkpoint mỗi ~1200 samples thực tế được collect
        # Dùng len(all_samples) × batch_size thay vì nhân world_size
        # vì all_samples chỉ collect ở rank 0
        n_collected = len(all_samples) * args.batch_size
        if dist.get_rank() == 0 and n_collected > 0 and n_collected % 1200 == 0:
            cands_tmp = np.concatenate(all_samples, axis=0)[:args.num_samples]
            decoded_sentences = []
            for seq in cands_tmp:
                seq = seq[seq > 2]
                decoded_sentences.append(tokenizer.decode(seq.tolist(), skip_special_tokens=True))

            gt_tmp = np.concatenate(ground_true_samples, axis=0)[:args.num_samples]
            ground_true_sentences = []
            for seq in gt_tmp:
                seq = seq[seq > 2]
                ground_true_sentences.append(
                    tokenizer.decode(seq.squeeze().tolist(), skip_special_tokens=True)
                )
            write_outputs(
                args=args,
                sentences=decoded_sentences,
                gt_sentences=ground_true_sentences,
                raw_sentences=cands_tmp,
                raw_gt_sentences=gt_tmp,
            )

    # Chỉ rank 0 có đủ all_samples — các rank khác all_samples = []
    dist.barrier()
    logger.log("sampling complete")

    if dist.get_rank() == 0:
        cands = np.concatenate(all_samples, axis=0)
        cands = cands[:args.num_samples]

        decoded_sentences = []
        for seq in cands:
            seq = seq[seq > 2]
            decoded_sentence = tokenizer.decode(seq.tolist(), skip_special_tokens=True)
            decoded_sentences.append(decoded_sentence)

        ground_true_sentences = []
        ground_true_samples = np.concatenate(ground_true_samples, axis=0)[:args.num_samples]
        for seq in ground_true_samples:
            seq = seq[seq > 2]
            ground_true_sentence = tokenizer.decode(seq.squeeze().tolist(), skip_special_tokens=True)
            ground_true_sentences.append(ground_true_sentence)

        write_outputs(
            args=args,
            sentences=decoded_sentences,
            gt_sentences=ground_true_sentences,
            raw_sentences=cands,
            raw_gt_sentences=ground_true_samples,
        )

def load_embeddings(checkpoint_path, tokenizer, emb_dim):
    embeddings = th.nn.Embedding(tokenizer.vocab_size, emb_dim)
    embeddings.load_state_dict(th.load(f'{checkpoint_path}/random_emb.torch'))
    return embeddings


def read_training_args(config_path):
    with open(config_path, "r") as f:
        return json.load(f)


def write_outputs(args: dict, sentences: List[str], gt_sentences: List[str], raw_sentences, raw_gt_sentences) -> None:
    model_dir = os.path.split(args.model_name_or_path)[0]
    model_base_name = os.path.split(args.model_name_or_path)[1]
    if args.generate_by_q:
        comments = f'predict_by_qsample_{args.seed}'
    elif args.generate_by_mix:
        comments = f'predict_by_mixsample_{args.generate_by_mix_prob}_{args.generate_by_mix_part}_{args.seed}'
    else:
        comments = f'normal_{args.seed}'
    num_samples = len(sentences)
    output_file_basepath = os.path.join(
        model_dir,
        f"{model_base_name}.samples_{num_samples}.steps-{args.diffusion_steps}.clamp-{args.clamp}-{comments}",
    ) + ".txt"
    with open(output_file_basepath, "w") as text_fout:
        for generated_sentence, ground_true_sentence in zip(sentences, gt_sentences):
            text_fout.write(json.dumps([generated_sentence, ground_true_sentence]) + "\n")

        print(f"written the decoded output to {output_file_basepath}")

    output_file_basepath = os.path.join(
        model_dir,
        f"{model_base_name}.samples_{num_samples}.steps-{args.diffusion_steps}.clamp-{args.clamp}.raw-output-ids-{comments}",
    ) + ".txt"
    with open(output_file_basepath, "w") as text_fout:
        for generated_sentence, ground_true_sentence in zip(raw_sentences, raw_gt_sentences):
            text_fout.write(json.dumps([generated_sentence.tolist(), ground_true_sentence.tolist()]) + "\n")

        print(f"written the decoded output to {output_file_basepath}")


if __name__ == "__main__":
    main()
