import torch
import torch.nn.functional as F
from torch import nn

from .nf import NormalizingFlow


class _PlanarFlow(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()

        self.w = nn.Parameter(torch.randn(dim))
        self.u = nn.Parameter(torch.randn(dim) * 0.1)
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # z is a B dimensional vector
        # Fix u so that the transformation is invertible
        wu = torch.dot(self.w, self.u)
        mwu = -1.0 + F.softplus(wu)
        u_hat = self.u + (mwu - wu) * self.w / (torch.dot(self.w, self.w) + 1e-8)

        # Apply the transformation to all the elements in the batch
        linear = torch.inner(self.w, z) + self.b  # (B,)
        h = torch.tanh(linear)  # (B,)
        z_transformed = z + torch.outer(h, u_hat)  # (B, D)

        # Compute the log determinant of the transformation for each
        # element of the batch
        log_det = torch.log(
            torch.abs(1 + (1 - h**2) * torch.dot(u_hat, self.w)) + 1e-8
        )  # (B,)

        return z_transformed, log_det


class PlanarFlowModel(NormalizingFlow):
    def __init__(self, dim: int, k: int) -> None:
        flows = [_PlanarFlow(dim) for _ in range(k)]
        super().__init__(dim, flows)
