import math
from collections.abc import Sequence

import torch
from torch import nn


class NormalizingFlow(nn.Module):
    def __init__(self, dim: int, flows: Sequence[nn.Module]) -> None:
        super().__init__()

        self.dim = dim
        self.flows = nn.ModuleList(flows)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Keep the same dtype and device as z
        total_log_det = z.new_zeros(z.shape[0])

        for flow in self.flows:
            z, log_det = flow(z)
            # Avoid in-place operations whenever autograd is involved
            total_log_det = total_log_det + log_det

        return z, total_log_det

    def sample(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the transformed samples and their log-likelihoods."""
        z0 = torch.randn(size=(n, self.dim))

        log_q0 = -0.5 * (z0**2 + math.log(2 * math.pi)).sum(dim=-1)

        zk, log_det = self(z0)

        return zk, log_q0 - log_det
