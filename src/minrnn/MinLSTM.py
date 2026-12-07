import torch
from minrnn.functions import log_g, parallel_scan_log
from torch.nn.functional import softplus


class MinLSTM(torch.nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.alpha = torch.nn.Linear(input_size, hidden_size)
        self.beta = torch.nn.Linear(input_size, hidden_size)
        self.gamma = torch.nn.Linear(input_size, hidden_size)

    def forward(self, x: torch.Tensor, h_0: torch.Tensor) -> torch.Tensor:
        diff = -softplus(-self.alpha(x)) - (-softplus(-self.beta(x)))
        log_f = -softplus(diff)
        log_i = -softplus(-diff)
        log_h_0 = log_g(h_0)
        log_tilde_h = log_g(self.gamma(x))
        return parallel_scan_log(
            log_f,
            torch.cat([log_h_0, log_i + log_tilde_h], dim=1),
        )
