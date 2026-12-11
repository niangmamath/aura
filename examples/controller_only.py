"""Level C: use the entropy gain controller alone, on top of your own RNN.

The controller is pure numpy / scalar state, carries no gradient, and can be
dropped into any recurrent architecture (RNN, Transformer, state-space, etc.).

Run: python examples/controller_only.py
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from aura.controllers import EntropyController, RandomController


class MyGRU(nn.Module):
    """A vanilla GRU where an external detached gain multiplies the recurrent
    projection at inference time."""

    def __init__(self, input_size: int = 1, hidden: int = 32):
        super().__init__()
        self.cell = nn.GRUCell(input_size, hidden)
        self.head = nn.Linear(hidden, 1)
        self.hidden = hidden

    def forward(self, x: torch.Tensor, controller) -> torch.Tensor:
        # x: [B, T, D]
        B, T, _ = x.shape
        h = torch.zeros(B, self.hidden, device=x.device)
        y_prev = torch.zeros(B, 1, device=x.device)
        out = []
        for t in range(T):
            h = self.cell(x[:, t, :], h)
            y = self.head(h)
            out.append(y)
            # Update the detached gain per batch element on the scalar signal.
            g = controller.step(y.detach().cpu().numpy(), y_prev.detach().cpu().numpy())
            # Apply the gain outside autograd (ablation-style): no .grad flows through.
            h = (h * g).detach() + (h - h.detach())  # keeps grad = original, scales value
            y_prev = y
        return torch.stack(out, dim=1)


def main() -> None:
    torch.manual_seed(0); np.random.seed(0)
    model = MyGRU(1, 32)
    xb = torch.randn(4, 50, 1)
    ctrl = EntropyController(ref=0.05, eta=0.02, g_bounds=(0.5, 4.0))
    ablation = RandomController(scale=0.05, eta=0.02, g_bounds=(0.5, 4.0))
    print("With entropy controller:")
    _ = model(xb, ctrl)
    print(f"  final gain = {ctrl.gain:.3f}")
    ctrl.reset()
    print("With random (ablation) controller:")
    _ = model(xb, ablation)
    print(f"  final gain = {ablation.gain:.3f}")


if __name__ == "__main__":
    main()
