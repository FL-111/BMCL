from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class SplitResult:


    train_indices: np.ndarray
    val_indices: np.ndarray
    anchor_indices: np.ndarray

    classes: np.ndarray

    train_counts: Dict[int, int]
    val_counts: Dict[int, int]
    anchor_counts: Dict[int, int]

    anchor_per_class: int
    val_ratio: float
    val_ratio_realized: float
    seed: int

    @property
    def total_train(self) -> int:
        return int(self.train_indices.size)

    @property
    def total_val(self) -> int:
        return int(self.val_indices.size)

    @property
    def total_anchor(self) -> int:
        return int(self.anchor_indices.size)

    @property
    def total(self) -> int:
        return self.total_train + self.total_val + self.total_anchor

    def metadata(self) -> dict:

        data = asdict(self)

        data.pop("train_indices")
        data.pop("val_indices")
        data.pop("anchor_indices")

        data["classes"] = self.classes.tolist()
        data["total_train"] = self.total_train
        data["total_val"] = self.total_val
        data["total_anchor"] = self.total_anchor
        data["total"] = self.total

        return data


def _to_numpy_1d(
    values: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    name: str,
) -> np.ndarray:

    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()

    array = np.asarray(values)

    if array.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape={array.shape}.")

    return np.ascontiguousarray(array, dtype=np.int64)


def _count_by_class(
    indices: np.ndarray,
    targets: np.ndarray,
    classes: np.ndarray,
) -> Dict[int, int]:

    selected_targets = targets[indices]

    return {
        int(cls): int(np.sum(selected_targets == cls))
        for cls in classes.tolist()
    }


def split_balanced_pool(
    targets: Sequence[int] | np.ndarray | torch.Tensor,
    balanced_indices: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    anchor_per_class: int,
    val_ratio: float,
    seed: int,
) -> SplitResult:


    y = _to_numpy_1d(targets, name="targets")
    balanced = _to_numpy_1d(balanced_indices, name="balanced_indices")

    if y.size == 0:
        raise ValueError("targets is empty.")

    if balanced.size == 0:
        raise ValueError("balanced_indices is empty.")

    if np.any(balanced < 0) or np.any(balanced >= y.shape[0]):
        raise IndexError(
            "balanced_indices contains values outside the targets array."
        )

    if np.unique(balanced).size != balanced.size:
        raise ValueError("balanced_indices contains duplicate indices.")

    if anchor_per_class < 0:
        raise ValueError(
            f"anchor_per_class must be >= 0, got {anchor_per_class}."
        )

    if not 0.0 < float(val_ratio) < 1.0:
        raise ValueError(f"val_ratio must lie in (0,1), got {val_ratio}.")

    balanced_targets = y[balanced]
    classes, counts = np.unique(balanced_targets, return_counts=True)

    if classes.size < 2:
        raise ValueError("The balanced pool must contain at least two classes.")


    if not np.all(counts == counts[0]):
        count_map = {
            int(cls): int(count)
            for cls, count in zip(classes.tolist(), counts.tolist())
        }
        raise ValueError(
            "balanced_indices is not actually class-balanced. "
            f"Observed counts: {count_map}"
        )

    n_balanced = int(balanced.size)
    n_val = int(round(n_balanced * float(val_ratio)))

    if n_val <= 0 or n_val >= n_balanced:
        raise ValueError(
            "val_ratio produces an invalid validation size. "
            f"Got val_ratio={val_ratio}, balanced_total={n_balanced}, "
            f"validation_size={n_val}."
        )

    rng = np.random.default_rng(seed)


    shuffled = balanced.copy()
    rng.shuffle(shuffled)

    val_indices = np.sort(shuffled[:n_val].astype(np.int64, copy=False))
    remaining = shuffled[n_val:].astype(np.int64, copy=False)


    anchor_parts = []
    train_parts = []

    remaining_targets = y[remaining]

    for cls in classes.tolist():
        cls = int(cls)
        cls_remaining = remaining[remaining_targets == cls].copy()


        if cls_remaining.size <= anchor_per_class:
            raise ValueError(
                "Global validation split leaves too few examples for clean "
                "anchors plus gradient training in class "
                f"{cls}: remaining={cls_remaining.size}, "
                f"anchor_per_class={anchor_per_class}."
            )


        rng.shuffle(cls_remaining)

        cls_anchor = cls_remaining[:anchor_per_class]
        cls_train = cls_remaining[anchor_per_class:]

        anchor_parts.append(cls_anchor)
        train_parts.append(cls_train)

    anchor_indices = np.sort(
        np.concatenate(anchor_parts).astype(np.int64, copy=False)
    )
    train_indices = np.sort(
        np.concatenate(train_parts).astype(np.int64, copy=False)
    )


    train_set = set(train_indices.tolist())
    val_set = set(val_indices.tolist())
    anchor_set = set(anchor_indices.tolist())

    if train_set & val_set:
        raise RuntimeError("Train and validation splits overlap.")

    if train_set & anchor_set:
        raise RuntimeError("Train and anchor splits overlap.")

    if val_set & anchor_set:
        raise RuntimeError("Validation and anchor splits overlap.")

    reconstructed = np.sort(
        np.concatenate([train_indices, val_indices, anchor_indices])
    )

    if not np.array_equal(reconstructed, np.sort(balanced)):
        raise RuntimeError(
            "Train/validation/anchor indices do not reconstruct the "
            "balanced pool exactly."
        )

    train_counts = _count_by_class(train_indices, y, classes)
    val_counts = _count_by_class(val_indices, y, classes)
    anchor_counts = _count_by_class(anchor_indices, y, classes)

    for cls in classes.tolist():
        cls = int(cls)

        if anchor_counts[cls] != anchor_per_class:
            raise RuntimeError(
                f"Class {cls} has incorrect anchor count: "
                f"{anchor_counts[cls]} != {anchor_per_class}."
            )

        if train_counts[cls] <= 0:
            raise RuntimeError(
                f"Class {cls} has no remaining gradient-training examples."
            )

    if sum(val_counts.values()) != n_val:
        raise RuntimeError("Per-class validation counts do not sum to total_val.")

    val_ratio_realized = float(n_val / n_balanced)

    return SplitResult(
        train_indices=train_indices,
        val_indices=val_indices,
        anchor_indices=anchor_indices,
        classes=classes.astype(np.int64, copy=False),
        train_counts=train_counts,
        val_counts=val_counts,
        anchor_counts=anchor_counts,
        anchor_per_class=int(anchor_per_class),
        val_ratio=float(val_ratio),
        val_ratio_realized=val_ratio_realized,
        seed=int(seed),
    )


def summarize_split(result: SplitResult) -> str:

    lines = [
        f"seed={result.seed}",
        f"classes={result.classes.tolist()}",
        f"val_ratio_requested={result.val_ratio:.6f}",
        f"val_ratio_realized={result.val_ratio_realized:.6f}",
        f"anchor_per_class={result.anchor_per_class}",
        f"total_train={result.total_train}",
        f"total_val={result.total_val}",
        f"total_anchor={result.total_anchor}",
        f"total={result.total}",
        "per-class:",
    ]

    for cls in result.classes.tolist():
        cls = int(cls)
        lines.append(
            f"  class {cls}: "
            f"train={result.train_counts[cls]}, "
            f"val={result.val_counts[cls]}, "
            f"anchor={result.anchor_counts[cls]}"
        )

    return "\n".join(lines)
