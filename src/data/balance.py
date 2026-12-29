from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class BalanceResult:


    selected_indices: np.ndarray
    classes: np.ndarray
    original_counts: Dict[int, int]
    balanced_counts: Dict[int, int]
    dropped_counts: Dict[int, int]
    n_min: int
    seed: int

    @property
    def total_original(self) -> int:
        return int(sum(self.original_counts.values()))

    @property
    def total_balanced(self) -> int:
        return int(len(self.selected_indices))

    @property
    def total_dropped(self) -> int:
        return self.total_original - self.total_balanced

    def metadata(self) -> dict:

        data = asdict(self)
        data.pop("selected_indices")
        data["classes"] = self.classes.tolist()
        data["total_original"] = self.total_original
        data["total_balanced"] = self.total_balanced
        data["total_dropped"] = self.total_dropped
        return data


def _to_numpy_1d(values: Sequence[int] | np.ndarray | torch.Tensor) -> np.ndarray:


    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()

    array = np.asarray(values)

    if array.ndim != 1:
        raise ValueError(
            f"Expected a 1-D array/tensor, got shape={array.shape}."
        )

    return np.ascontiguousarray(array, dtype=np.int64)


def balance_by_min_count(
    targets: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    seed: int,
    candidate_indices: Optional[
        Sequence[int] | np.ndarray | torch.Tensor
    ] = None,
    expected_num_classes: Optional[int] = None,
) -> BalanceResult:


    y = _to_numpy_1d(targets)

    if y.size == 0:
        raise ValueError("Cannot balance an empty target array.")

    if candidate_indices is None:
        indices = np.arange(y.shape[0], dtype=np.int64)
    else:
        indices = _to_numpy_1d(candidate_indices)

        if indices.size == 0:
            raise ValueError("candidate_indices is empty.")

        if np.any(indices < 0) or np.any(indices >= y.shape[0]):
            raise IndexError(
                "candidate_indices contains values outside the target array."
            )

        if np.unique(indices).size != indices.size:
            raise ValueError("candidate_indices contains duplicate indices.")

    candidate_targets = y[indices]
    classes, counts = np.unique(candidate_targets, return_counts=True)

    if expected_num_classes is not None:
        if expected_num_classes <= 1:
            raise ValueError(
                f"expected_num_classes must be > 1, got {expected_num_classes}."
            )

        expected_classes = np.arange(expected_num_classes, dtype=np.int64)

        if not np.array_equal(classes, expected_classes):
            raise ValueError(
                "Candidate pool classes do not match the expected class IDs. "
                f"Expected {expected_classes.tolist()}, "
                f"found {classes.tolist()}."
            )

    if classes.size < 2:
        raise ValueError(
            "Balancing requires at least two represented classes."
        )

    n_min = int(counts.min())
    if n_min <= 0:
        raise RuntimeError("Internal error: minimum class count is not positive.")

    rng = np.random.default_rng(seed)

    selected_parts = []
    original_counts: Dict[int, int] = {}
    balanced_counts: Dict[int, int] = {}
    dropped_counts: Dict[int, int] = {}

    for cls, count in zip(classes.tolist(), counts.tolist()):
        cls = int(cls)
        count = int(count)

        cls_indices = indices[candidate_targets == cls]

        if cls_indices.size != count:
            raise RuntimeError(
                f"Internal count mismatch for class {cls}: "
                f"{cls_indices.size} != {count}."
            )

        if count == n_min:
            chosen = cls_indices.copy()
        else:
            chosen = rng.choice(
                cls_indices,
                size=n_min,
                replace=False,
            )

        selected_parts.append(chosen.astype(np.int64, copy=False))

        original_counts[cls] = count
        balanced_counts[cls] = n_min
        dropped_counts[cls] = count - n_min

    selected_indices = np.sort(
        np.concatenate(selected_parts).astype(np.int64, copy=False)
    )


    expected_total = n_min * len(classes)
    if selected_indices.size != expected_total:
        raise RuntimeError(
            "Balanced sample count is inconsistent with K * N_min."
        )

    selected_targets = y[selected_indices]
    final_classes, final_counts = np.unique(
        selected_targets,
        return_counts=True,
    )

    if not np.array_equal(final_classes, classes):
        raise RuntimeError("Balanced pool class IDs changed unexpectedly.")

    if not np.all(final_counts == n_min):
        raise RuntimeError(
            "Balanced pool is not class-balanced after sampling."
        )

    return BalanceResult(
        selected_indices=selected_indices,
        classes=classes.astype(np.int64, copy=False),
        original_counts=original_counts,
        balanced_counts=balanced_counts,
        dropped_counts=dropped_counts,
        n_min=n_min,
        seed=int(seed),
    )


def summarize_balance(result: BalanceResult) -> str:


    lines = [
        f"seed={result.seed}",
        f"classes={result.classes.tolist()}",
        f"N_min={result.n_min}",
        f"total_original={result.total_original}",
        f"total_balanced={result.total_balanced}",
        f"total_dropped={result.total_dropped}",
        "per-class:",
    ]

    for cls in result.classes.tolist():
        cls = int(cls)
        lines.append(
            f"  class {cls}: "
            f"{result.original_counts[cls]} -> "
            f"{result.balanced_counts[cls]} "
            f"(dropped {result.dropped_counts[cls]})"
        )

    return "\n".join(lines)
