import torch.nn as _nn


class _Stub(_nn.Module):
    def __init__(self, *a, **k):
        super().__init__()

    def reset_parameters(self):
        pass

    def forward(self, *a, **k):
        raise RuntimeError("torch_geometric is not installed (stub module): the graph branch cannot run")


GATConv = GraphConv = Linear = _Stub


def to_hetero(*a, **k):
    raise RuntimeError("torch_geometric stub: to_hetero is not available")
