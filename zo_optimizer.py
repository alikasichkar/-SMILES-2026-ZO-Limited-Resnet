from __future__ import annotations
from typing import Callable
import torch.nn as nn


class ZeroOrderOptimizer:

    def __init__(self, model: nn.Module, lr: float = 1e-3) -> None:
        self.model = model
        self.lr = lr               # kept for interface compatibility, unused
        self.layer_names: list[str] = []   # empty → no parameters are tuned

    def step(self, loss_fn: Callable[[], float]) -> float:
        # Only evaluate the loss, no parameter change.
        return float(loss_fn())