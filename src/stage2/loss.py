from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .revision import restricted_log_softmax, validate_gamma

Reduction = Literal["none", "mean", "sum"]


def _validate_q_hat(q_hat: torch.Tensor) -> None:
    if not isinstance(q_hat, torch.Tensor):
        raise TypeError(f"q_hat must be a torch.Tensor, got {type(q_hat).__name__}.")
    if q_hat.ndim != 2 or q_hat.shape[0] != q_hat.shape[1]:
        raise ValueError(f"q_hat must be square [K,K], got shape={tuple(q_hat.shape)}.")
    if q_hat.shape[0] <= 1:
        raise ValueError(f"q_hat must have K>1, got K={q_hat.shape[0]}.")
    if not q_hat.is_floating_point():
        raise TypeError(f"q_hat must be floating point, got dtype={q_hat.dtype}.")
    if not torch.all(torch.isfinite(q_hat)):
        raise ValueError("q_hat contains NaN or Inf.")
    if torch.any(q_hat < 0) or torch.any(q_hat > 1):
        raise ValueError("q_hat entries must lie in [0,1].")
    if torch.any(torch.diagonal(q_hat) != 0):
        raise ValueError("q_hat diagonal must be exactly zero.")


def _validate_inputs(logits: torch.Tensor, weak_targets: torch.Tensor, *, k: int) -> None:
    if logits.ndim != 2 or weak_targets.ndim != 2:
        raise ValueError("logits and weak_targets must both have shape [B,K].")
    if logits.shape != weak_targets.shape:
        raise ValueError("logits and weak_targets must have identical shape [B,K].")
    if logits.shape[0] == 0 or logits.shape[1] != k:
        raise ValueError("Invalid Stage-2 batch shape.")
    if not logits.is_floating_point():
        raise TypeError("logits must be floating point.")
    invalid = (weak_targets != 0) & (weak_targets != 1)
    if torch.any(invalid):
        raise ValueError("weak_targets must contain only binary 0/1 values.")


class SetLikelihoodLoss(nn.Module):


    def __init__(self, q_hat: torch.Tensor, *, reduction: Reduction = "mean", gamma: float = 0.0) -> None:
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError("reduction must be 'none', 'mean', or 'sum'.")
        q = q_hat.detach().to(dtype=torch.float32).contiguous()
        _validate_q_hat(q)
        self.register_buffer("q_hat", q, persistent=True)
        self.register_buffer("log_q", torch.log(q), persistent=False)
        self.register_buffer("log_one_minus_q", torch.log1p(-q), persistent=False)
        self.reduction = reduction
        self.gamma = validate_gamma(gamma)

    @property
    def num_classes(self) -> int:
        return int(self.q_hat.shape[0])

    def forward(self, logits: torch.Tensor, weak_targets: torch.Tensor) -> torch.Tensor:
        _validate_inputs(logits, weak_targets, k=self.num_classes)
        z = weak_targets.to(device=logits.device, dtype=torch.bool)
        log_q = self.log_q.to(device=logits.device, dtype=logits.dtype)
        log_1mq = self.log_one_minus_q.to(device=logits.device, dtype=logits.dtype)


        log_transition = torch.where(
            z[:, None, :],
            log_q[None, :, :],
            log_1mq[None, :, :],
        ).sum(dim=-1)

        log_g = restricted_log_softmax(logits, self.gamma)
        log_set_prob = torch.logsumexp(log_g + log_transition, dim=1)
        if not torch.all(torch.isfinite(log_set_prob)):
            bad = int((~torch.isfinite(log_set_prob)).sum().item())
            raise FloatingPointError(
                f"Non-finite Stage-2 set likelihood for {bad} sample(s)."
            )

        nll = -log_set_prob
        if self.reduction == "none":
            return nll
        if self.reduction == "sum":
            return nll.sum()
        return nll.mean()


if __name__ == "__main__":
    q = torch.tensor(
        [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
        dtype=torch.float32,
    )
    criterion = SetLikelihoodLoss(q)
    logits = torch.tensor([[0.2, -0.1, 0.3], [0.0, 0.0, 0.0]])
    weak = torch.tensor([[0, 1, 0], [0, 0, 0]], dtype=torch.uint8)
    loss = criterion(logits, weak)
    assert loss.ndim == 0 and torch.isfinite(loss)
    print(f"Stage-2 set-likelihood smoke test passed. loss={loss.item():.6f}")
