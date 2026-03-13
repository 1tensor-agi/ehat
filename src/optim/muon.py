from __future__ import annotations

import torch


def zeropower_via_newtonschulz5(
    grad: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Approximate the nearest orthogonal matrix using a stable Newton-Schulz iteration.
    """
    if grad.ndim != 2:
        raise ValueError(f"Muon only supports 2D tensors, got shape {tuple(grad.shape)}")

    a, b, c = (3.4445, -4.7750, 2.0315)
    x = grad.to(torch.bfloat16)
    x = x / (x.norm() + eps)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.transpose(0, 1)
    for _ in range(steps):
        aa = x @ x.transpose(0, 1)
        bb = aa @ x
        x = a * x + b * bb + c * (aa @ bb)
    if transposed:
        x = x.transpose(0, 1)
    return x.to(dtype=grad.dtype)


class Muon(torch.optim.Optimizer):
    """
    Standard Muon update for 2D projection matrices, without speedrun-specific sharding.
    """

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        backend_steps: int = 5,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            backend_steps=backend_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            backend_steps = group["backend_steps"]

            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.ndim != 2:
                    raise ValueError(
                        f"Muon parameter must be 2D, got {tuple(param.shape)}"
                    )

                grad = param.grad
                state = self.state[param]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(grad)
                update = grad.add(buf, alpha=momentum) if nesterov else buf
                update = zeropower_via_newtonschulz5(update, steps=backend_steps)
                update = update * (max(update.size(0), update.size(1)) ** 0.5)
                param.add_(update, alpha=-lr)

        return loss
