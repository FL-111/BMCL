from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn


Reduction = Literal["none", "mean", "sum"]


class Stage1BCELoss(nn.Module):


    def __init__(self, reduction: Reduction = "mean") -> None:
        super().__init__()

        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(
                "reduction must be one of {'none', 'mean', 'sum'}, "
                f"got {reduction!r}."
            )

        self.reduction = reduction
        self._criterion = nn.BCEWithLogitsLoss(reduction=reduction)

    def forward(
        self,
        logits: torch.Tensor,
        weak_targets: torch.Tensor,
    ) -> torch.Tensor:


        _validate_stage1_inputs(logits, weak_targets)


        targets = weak_targets.to(
            device=logits.device,
            dtype=logits.dtype,
        )

        return self._criterion(logits, targets)


def stage1_bce_loss(
    logits: torch.Tensor,
    weak_targets: torch.Tensor,
    *,
    reduction: Reduction = "mean",
) -> torch.Tensor:


    criterion = Stage1BCELoss(reduction=reduction)
    return criterion(logits, weak_targets)


def _validate_stage1_inputs(
    logits: torch.Tensor,
    weak_targets: torch.Tensor,
) -> None:


    if not isinstance(logits, torch.Tensor):
        raise TypeError(
            f"logits must be a torch.Tensor, got {type(logits).__name__}."
        )

    if not isinstance(weak_targets, torch.Tensor):
        raise TypeError(
            "weak_targets must be a torch.Tensor, "
            f"got {type(weak_targets).__name__}."
        )

    if logits.ndim != 2:
        raise ValueError(
            f"logits must have shape [B, K], got {tuple(logits.shape)}."
        )

    if weak_targets.ndim != 2:
        raise ValueError(
            "weak_targets must have shape [B, K], "
            f"got {tuple(weak_targets.shape)}."
        )

    if logits.shape != weak_targets.shape:
        raise ValueError(
            "logits and weak_targets must have identical shape [B, K], "
            f"got logits={tuple(logits.shape)} and "
            f"weak_targets={tuple(weak_targets.shape)}."
        )

    if logits.shape[0] == 0:
        raise ValueError("Batch dimension B must be positive.")

    if logits.shape[1] <= 1:
        raise ValueError(
            f"Number of classes K must be > 1, got K={logits.shape[1]}."
        )

    if not logits.is_floating_point():
        raise TypeError(
            f"logits must be floating point, got dtype={logits.dtype}."
        )


    if weak_targets.numel() > 0:
        invalid = (weak_targets != 0) & (weak_targets != 1)
        if torch.any(invalid):
            raise ValueError(
                "weak_targets must be binary multi-hot indicators containing "
                "only 0/1 values."
            )


@torch.no_grad()
def stage1_probabilities(logits: torch.Tensor) -> torch.Tensor:


    if logits.ndim != 2:
        raise ValueError(
            f"logits must have shape [B, K], got {tuple(logits.shape)}."
        )

    if not logits.is_floating_point():
        raise TypeError(
            f"logits must be floating point, got dtype={logits.dtype}."
        )

    return torch.sigmoid(logits)


if __name__ == "__main__":


    logits = torch.tensor(
        [
            [0.2, -1.0, 1.3, 0.4],
            [-0.5, 0.8, 0.1, -1.2],
        ],
        dtype=torch.float32,
    )

    weak_targets = torch.tensor(
        [
            [0, 0, 1, 0],
            [0, 1, 0, 0],
        ],
        dtype=torch.uint8,
    )

    loss = stage1_bce_loss(
        logits,
        weak_targets,
        reduction="mean",
    )

    assert loss.ndim == 0
    assert torch.isfinite(loss)


    generic_targets = torch.tensor(
        [
            [1, 0, 1, 0],
            [0, 0, 0, 0],
        ],
        dtype=torch.uint8,
    )

    generic_loss = stage1_bce_loss(
        logits,
        generic_targets,
        reduction="mean",
    )

    assert torch.isfinite(generic_loss)

    probs = stage1_probabilities(logits)
    assert probs.shape == logits.shape
    assert torch.all((probs >= 0) & (probs <= 1))

    print(f"Stage-1 BCE smoke test passed. loss={loss.item():.6f}")
