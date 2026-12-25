from collections.abc import Callable

import torch

LogPot = Callable[[torch.Tensor], torch.Tensor]


def _w1(z1: torch.Tensor) -> torch.Tensor:
    return torch.sin(2.0 * torch.pi * z1 / 4.0)


def _w2(z1: torch.Tensor) -> torch.Tensor:
    return 3.0 * torch.exp(-0.5 * ((z1 - 1) / 0.6) ** 2)


def _w3(z1: torch.Tensor) -> torch.Tensor:
    return 3.0 * torch.sigmoid((z1 - 1) / 0.3)


def log_pot_1(z: torch.Tensor) -> torch.Tensor:
    """Two symmetric crescents (Rezende & Mohamed 2015, Table 1, U1)."""
    assert z.shape[-1] == 2, f"Expected last dim 2, got {z.shape[-1]}"

    z1 = z[..., 0]
    norm = torch.linalg.vector_norm(z, dim=-1)
    ring = -0.5 * ((norm - 2.0) / 0.4) ** 2
    a = -0.5 * ((z1 - 2.0) / 0.6) ** 2
    b = -0.5 * ((z1 + 2.0) / 0.6) ** 2

    return ring + torch.logaddexp(a, b)


def log_pot_2(z: torch.Tensor) -> torch.Tensor:
    """Sinusoidal wave (Rezende & Mohamed 2015, Table 1, U2)."""
    assert z.shape[-1] == 2, f"Expected last dim 2, got {z.shape[-1]}"

    z1, z2 = z[..., 0], z[..., 1]

    return -0.5 * ((z2 - _w1(z1)) / 0.4) ** 2


def log_pot_3(z: torch.Tensor) -> torch.Tensor:
    """Two branch wave (Rezende & Mohamed 2015, Table 1, U3)."""
    assert z.shape[-1] == 2, f"Expected last dim 2, got {z.shape[-1]}"

    z1, z2 = z[..., 0], z[..., 1]
    w1 = _w1(z1)
    w2 = _w2(z1)
    a = -0.5 * ((z2 - w1) / 0.35) ** 2
    b = -0.5 * ((z2 - w1 + w2) / 0.35) ** 2

    return torch.logaddexp(a, b)


def log_pot_4(z: torch.Tensor) -> torch.Tensor:
    """Splitting wave (Rezende & Mohamed 2015, Table 1, U4)."""
    assert z.shape[-1] == 2, f"Expected last dim 2, got {z.shape[-1]}"

    z1, z2 = z[..., 0], z[..., 1]
    w1 = _w1(z1)
    w3 = _w3(z1)
    a = -0.5 * ((z2 - w1) / 0.4) ** 2
    b = -0.5 * ((z2 - w1 + w3) / 0.35) ** 2

    return torch.logaddexp(a, b)


POTENTIALS = {
    "pot_1": log_pot_1,
    "pot_2": log_pot_2,
    "pot_3": log_pot_3,
    "pot_4": log_pot_4,
}
