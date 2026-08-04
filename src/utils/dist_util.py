"""
Helpers for distributed training.
"""

import io
import os
import socket

import blobfile as bf
from mpi4py import MPI
import torch as th
import torch.distributed as dist

# Change this to reflect your cluster layout.
# The GPU for a given rank is (rank % GPUS_PER_NODE).
GPUS_PER_NODE = 10 #8

SETUP_RETRY_COUNT = 3


def setup_dist():
    """
    Setup a distributed process group.
    """
    if dist.is_initialized():
        return

    comm = MPI.COMM_WORLD
    backend = "gloo" if not th.cuda.is_available() else "nccl"

    if backend == "gloo":
        hostname = "localhost"
    else:
        hostname = socket.gethostbyname(socket.getfqdn())
    os.environ["MASTER_ADDR"] = comm.bcast(hostname, root=0)
    os.environ["RANK"] = str(comm.rank)
    os.environ["WORLD_SIZE"] = str(comm.size)


    port = comm.bcast(_find_free_port(), root=0)
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend=backend, init_method="env://")


def dev():
    """
    Get the device to use for torch.distributed.
    """
    if th.cuda.is_available():
        return th.device(f"cuda:{MPI.COMM_WORLD.Get_rank() % GPUS_PER_NODE}")
    return th.device("cpu")


# src/utils/dist_util.py

import os
import io
import torch

def _resolve_ckpt_file(path: str) -> str:
    """
    If `path` is a directory, try to pick a plausible checkpoint file inside.
    Preference: *.safetensors > *.bin > *.pt (by newest mtime).
    If `path` is a file, just return it.
    """
    if os.path.isfile(path):
        return path

    if not os.path.isdir(path):
        raise FileNotFoundError(f"Checkpoint path not found: {path}")

    cand = []
    for ext in (".safetensors", ".bin", ".pt"):
        for name in os.listdir(path):
            if name.endswith(ext):
                full = os.path.join(path, name)
                cand.append((os.path.getmtime(full), full))
    if not cand:
        raise FileNotFoundError(f"No checkpoint file (*.safetensors|*.bin|*.pt) under dir: {path}")

    cand.sort(reverse=True)  # newest first
    return cand[0][1]


def _load_state_from_file(file_path: str):
    """
    Load a state_dict from file_path. Supports .safetensors and torch pickled files.
    If the file contains a wrapper dict with key 'state_dict', unwrap it.
    """
    if file_path.endswith(".safetensors"):
        try:
            from safetensors.torch import load_file as st_load_file
        except ImportError as e:
            raise RuntimeError("Please `pip install safetensors` to load .safetensors checkpoints") from e
        sd = st_load_file(file_path, device="cpu")
    else:
        sd = torch.load(file_path, map_location="cpu")

    # unwrap common patterns
    if isinstance(sd, dict):
        for k in ("state_dict", "model", "module", "net", "ema_model"):
            if k in sd and isinstance(sd[k], dict):
                return sd[k]
    return sd


def load_state_dict(path: str, **kwargs):
    """
    Bulletproof loader:
    - Resolve path (dir -> pick newest plausible file)
    - Each rank loads locally from disk (avoid mpi4py broadcast entirely)
    """
    file_path = _resolve_ckpt_file(path)
    sd = _load_state_from_file(file_path)

    if not isinstance(sd, dict):
        raise TypeError(f"Loaded checkpoint is not a dict-like state_dict: type={type(sd)} from {file_path}")

    # sanity: keys should be strings
    if not all(isinstance(k, str) for k in sd.keys()):
        raise ValueError("state_dict keys are not strings; got malformed checkpoint")

    return sd

def load_state_dict2(path, **kwargs):
    """
    Load a PyTorch file without redundant fetches across MPI ranks.
    """
    if MPI.COMM_WORLD.Get_rank() == 0:
        with bf.BlobFile(path, "rb") as f:
            data = f.read()
    else:
        data = None
    data = MPI.COMM_WORLD.bcast(data)
    return th.load(io.BytesIO(data), **kwargs)


def sync_params(params):
    """
    Synchronize a sequence of Tensors across ranks from rank 0.
    """
    for p in params:
        with th.no_grad():
            dist.broadcast(p, 0)


def _find_free_port():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.getsockname()[1]
    finally:
        s.close()
