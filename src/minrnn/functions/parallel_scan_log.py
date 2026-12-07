import torch
from torch.nn.functional import pad

"""
Computes h_{1:t} given log coefficients and log values.
Based on Heinsen (2023).

log_coefficients: (batch_size, seq_len, hidden_size)
log_values: (batch_size, seq_len + 1, hidden_size)
"""


def parallel_scan_log(
    log_coefficients: torch.Tensor, log_values: torch.Tensor
) -> torch.Tensor:
    a_star = pad(torch.cumsum(log_coefficients, dim=1), (0, 0, 1, 0))
    log_h0_plus_b_star = torch.logcumsumexp(log_values - a_star, dim=1)
    log_h = a_star + log_h0_plus_b_star
    return torch.exp(log_h)
