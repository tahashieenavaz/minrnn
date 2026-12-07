import torch
from minrnn.functions import log_g, parallel_scan_log
from torch.nn.functional import softplus


class MinGRU(torch.nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.alpha = torch.nn.Linear(input_size, hidden_size)
        self.beta = torch.nn.Linear(input_size, hidden_size)

    def forward(self, x: torch.Tensor, h_0: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        if h_0 is None:
            h_0 = torch.zeros(
                batch_size, self.alpha.out_features, device=x.device, dtype=x.dtype
            )
        k = self.alpha(x)
        log_z = -softplus(-k)
        log_coefficients = -softplus(k)
        log_h_0 = log_g(h_0).unsqueeze(1)
        log_tilde_h = log_g(self.beta(x))
        return parallel_scan_log(
            log_coefficients,
            torch.cat([log_h_0, log_z + log_tilde_h], dim=1),
        )
