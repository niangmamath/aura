"""Level B: embed AURAv2 as a drop-in nn.Module inside your own pipeline.

Here we add our own feature encoder before AURAv2 and our own loss afterwards.

Run: python examples/custom_rnn.py
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from aura import AURAv2


class MyPipeline(nn.Module):
    def __init__(self, in_features: int = 3, hidden: int = 64):
        super().__init__()
        # Your own input encoder (e.g. for multivariate inputs).
        self.encoder = nn.Linear(in_features, 1)
        # AURAv2 as a sequence module.
        self.aura = AURAv2(
            input_size=1,
            hidden_size=hidden,
            controller="entropy",
            initial_gain=1.2,
            spectral_scale=1.3,
        )
        # Your own task head (e.g. classification over K classes).
        self.head = nn.Linear(1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, in_features]
        z = self.encoder(x)              # [B, T, 1]
        y = self.aura(z)                 # [B, T, 1]
        return self.head(y)              # [B, T, 1]


def main() -> None:
    torch.manual_seed(0)
    model = MyPipeline(in_features=3, hidden=32)
    xb = torch.randn(16, 64, 3)
    yb = torch.randn(16, 64, 1)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    for step in range(10):
        optim.zero_grad()
        pred = model(xb)
        loss = loss_fn(pred, yb)
        loss.backward()
        optim.step()
        print(f"step {step}: loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
