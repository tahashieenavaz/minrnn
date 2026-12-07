import torch
from torch.nn.functional import relu, softplus


def log_g(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x >= 0, (relu(x) + 0.5).log(), -softplus(-x))
