import matplotlib.pyplot as plt
import torch

from flows import FLOW_MODELS, NormalizingFlow
from potentials import POTENTIALS, LogPot


def train(
    model: NormalizingFlow,
    log_pot: LogPot,
    batch_size: int = 512,
    steps: int = 20_000,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
) -> None:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=steps,
        eta_min=1e-4,
    )

    for step in range(steps):
        optimizer.zero_grad()
        zk, log_qk = model.sample(batch_size)

        # Annealing to avoid mode collapse
        beta = min(1, 0.01 + step / 500)
        loss = (log_qk - beta * log_pot(zk)).mean()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % 1000 == 0 or step + 1 == steps:
            print(f"Step {step:>5d} | Loss: {loss.item():>7.4f}")


def main() -> None:
    xs = torch.linspace(-4, 4, steps=1000)
    ys = torch.linspace(-4, 4, steps=1000)

    grid_x, grid_y = torch.meshgrid(xs, ys, indexing="xy")
    grid = torch.stack([grid_x, grid_y], dim=-1)

    _, axes = plt.subplots(
        nrows=len(POTENTIALS),
        ncols=len(FLOW_MODELS) + 1,
        figsize=(8, 15),
        layout="constrained",
    )

    for (ax_true, ax_flow), log_pot in zip(axes, POTENTIALS.values()):
        torch.manual_seed(0)
        model = FLOW_MODELS["Planar"](dim=2, k=32)
        train(model, log_pot=log_pot, steps=10_000, lr=5e-3)

        pot = torch.exp(log_pot(grid))
        ax_true.imshow(pot, cmap="magma", origin="lower", extent=(-4, 4, -4, 4))
        ax_true.set(xticks=[], yticks=[], aspect="equal")

        with torch.no_grad():
            zk, _ = model.sample(1_000_000)

        ax_flow.hist2d(
            zk[:, 0], zk[:, 1], bins=200, range=[[-4, 4], [-4, 4]], cmap="magma"
        )
        ax_flow.set(xticks=[], yticks=[], aspect="equal")

    plt.show()


if __name__ == "__main__":
    main()
