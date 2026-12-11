"""
main_v2.py — fine-tune HyRe-DDPM v2 from the LED initialisation (see hyre_v2.py for what changes and why).
Run INSIDE the project folder of the dataset (it imports the project's model_utils / dataloader / src):

  cd $BASE/LDSum_diff_v4_dynamic_saved_off2
  PYTHONPATH=$PWD python <hyre_scripts>/v2/main_v2.py \
      --base_args results_govreport/training_args.json --out $OUT/train_v2/govreport_frozen \
      --dec_mode frozen --total_steps 1500 --micro 4 --accum 6

--base_args takes the dataset paths, the LED initialisation (pretrained_primer), the input/target lengths
and the model hyper-parameters of the submitted run, so v2 differs ONLY in what hyre_v2.py changes.
Steps are OPTIMIZER steps (effective batch = micro x accum). Resumes automatically from <out>/state_latest.pt.
"""
import os as _os
# B200 (sm_100) with an older torch build runs PTX kernels that the driver JIT-compiles on first use (CPU-bound,
# minutes). The default JIT cache (256 MB) is too small for LED-large -> kernels are evicted and recompiled
# again and again. A large, persistent cache makes this a one-time cost.
_os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(4 * 1024 ** 3))
_os.environ.setdefault("CUDA_CACHE_PATH", _os.path.join(_os.path.expanduser("~"), ".nv", "ComputeCache"))
import argparse
import faulthandler
import signal
import importlib
import json
import os
import sys

import torch as th
from transformers import AutoTokenizer, set_seed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

# stand-ins for torch_geometric / blobfile / mpi4py, used only if the real package is missing (appended to sys.path)
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_compat"))
import remap_util  # noqa: E402  (must come before transformers models are loaded)
remap_util._install_hf_remap()
import hyre_v2  # noqa: E402
from trainer_v2 import TrainerV2  # noqa: E402


def remap(v):
    return remap_util._remap_str(v)


def main():
    faulthandler.register(signal.SIGUSR1, all_threads=True)   # kill -USR1 <pid> prints where it is
    p = argparse.ArgumentParser()
    p.add_argument("--base_args", required=True, help="training_args.json of the submitted run of this dataset")
    p.add_argument("--out", required=True)
    p.add_argument("--dataloader", default=os.environ.get("HYRE_DATALOADER") or "dataloading_mem_infer")
    p.add_argument("--train_split", default="train")
    p.add_argument("--valid_split", default="validation")
    p.add_argument("--primer", default="", help="override the LED initialisation (default: pretrained_primer)")
    # v2 options (defaults: hyre_v2.V2_DEFAULTS)
    for k, v in hyre_v2.V2_DEFAULTS.items():
        p.add_argument(f"--{k}", type=(lambda s: s.lower() in ("1", "true", "yes")) if isinstance(v, bool) else type(v),
                       default=v)
    # optimisation
    p.add_argument("--lr", type=float, default=1e-4, help="new modules")
    p.add_argument("--dec_lr", type=float, default=1e-5, help="decoder (xattn / full)")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--total_steps", type=int, default=1500)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--accum", type=int, default=6)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--save_every", type=int, default=250)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--n_val_batches", type=int, default=25)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--bf16", type=int, default=1)
    p.add_argument("--grad_ckpt", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=10708)
    p.add_argument("--profile", type=int, default=0, help="N>0: time N micro-batches part by part, then exit")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    set_seed(a.seed)
    th.backends.cuda.matmul.allow_tf32 = True
    th.backends.cudnn.allow_tf32 = True

    if a.prefix == "none" and a.dec_mode == "frozen":
        raise SystemExit("prefix=none with a frozen decoder IS the LED initialisation: nothing to train. "
                         "Use it as the control directly (led-init), or use --dec_mode xattn/full.")

    from args_utils import create_argparser, args_to_dict, model_and_diffusion_defaults
    from model_utils import create_model_and_diffusion
    loader = importlib.import_module(a.dataloader)

    args = create_argparser().parse_args([])
    base = json.load(open(remap(a.base_args)))
    base = {k: remap(v) for k, v in base.items()}
    args.__dict__.update(base)
    if a.primer:
        args.pretrained_primer = a.primer
    # the LED weights are loaded from config_name: make sure it IS the initialisation
    args.config_name = args.pretrained_primer
    remap_util.remap_all(args.__dict__)
    print(f"[v2] HYRE_PATH_REMAP={os.environ.get('HYRE_PATH_REMAP')}")
    print(f"[v2] torch {th.__version__} cuda {th.version.cuda} | arch list {th.cuda.get_arch_list()} | "
          f"device capability {th.cuda.get_device_capability()} | CUDA_CACHE_MAXSIZE={os.environ.get('CUDA_CACHE_MAXSIZE')} "
          f"CUDA_CACHE_PATH={os.environ.get('CUDA_CACHE_PATH')}")
    if not os.path.isdir(args.pretrained_primer):
        raise SystemExit(f"LED initialisation not found: {args.pretrained_primer} (set --primer or HYRE_PATH_REMAP)")
    args.batch_size = a.micro
    args.checkpoint_path = a.out
    args.resume_checkpoint = ""
    print(f"[v2] dataset {args.data_path}{args.dataset_name}  init {args.pretrained_primer}")

    tok = AutoTokenizer.from_pretrained(args.pretrained_primer)
    args.vocab_size = tok.vocab_size
    model, diffusion = create_model_and_diffusion(pad_tok_id=tok.pad_token_id, resume_checkpoint="",
                                                  **args_to_dict(args, model_and_diffusion_defaults().keys()))
    v2cfg = {k: getattr(a, k) for k in hyre_v2.V2_DEFAULTS}
    v2cfg["primer_path"] = v2cfg.get("primer_path") or args.pretrained_primer
    hyre_v2.attach_v2(model, v2cfg)
    object.__setattr__(model, "v2_tok", tok)          # for clean_targets (not a module, not saved)
    new_params, dec_params = hyre_v2.configure_trainable(model, a.dec_mode)
    if a.grad_ckpt:
        if a.prefix == "gated":
            # the gated attentions read the prefix from outside the layer call: only NON-reentrant checkpointing
            # propagates gradients to it (reentrant would silently give the gate/plan no gradient)
            try:
                model.input_transformers.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                print("[v2] this transformers has no non-reentrant checkpointing: decoder checkpointing OFF for gated")
        else:
            model.input_transformers.gradient_checkpointing_enable()
        model.input_transformers.config.use_cache = False
    dev = th.device("cuda")
    model.to(dev)

    # same json layout as the submitted runs (hyre_scripts/load_model reads it) + the v2 block
    ta = dict(args.__dict__)
    ta["hyre_v2"] = v2cfg
    ta["hyre_v2_train"] = {k: getattr(a, k) for k in ["lr", "dec_lr", "weight_decay", "total_steps", "warmup", "micro",
                                                       "accum", "clip", "ema", "seed", "dataloader", "base_args"]}
    json.dump(ta, open(os.path.join(a.out, "training_args.json"), "w"), indent=2, default=str)

    n_new = sum(p.numel() for p in new_params)
    n_dec = sum(p.numel() for p in dec_params)
    print(f"[v2] trainable: new modules {n_new/1e6:.1f}M, decoder {n_dec/1e6:.1f}M, "
          f"total params {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    train = loader.get_dataloader_summ(args, tok, a.train_split, a.num_workers, True)
    val = loader.get_dataloader_summ(args, tok, a.valid_split, 1, False)
    if a.profile:
        a.n_val_batches = 1
    tr = TrainerV2(model, diffusion, train, val, new_params, dec_params, a)
    tr.profile(a.profile) if a.profile else tr.run()


if __name__ == "__main__":
    main()
