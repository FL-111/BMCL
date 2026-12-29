from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class CandidateBernoulliResult:
    sample_indices: np.ndarray
    true_labels: np.ndarray
    weak_labels: np.ndarray
    q_true: np.ndarray
    num_classes: int
    seed: int
    setting_name: str

    @property
    def num_samples(self) -> int:
        return int(self.sample_indices.size)

    @property
    def empirical_empty_rate(self) -> float:
        return float(np.mean(self.weak_labels.sum(axis=1) == 0))

    @property
    def empirical_mean_set_size(self) -> float:
        return float(self.weak_labels.sum(axis=1).mean())

    def metadata(self) -> dict:
        q = self.q_true
        row_sums = q.sum(axis=1)
        empty_by_class = np.prod(1.0 - q, axis=1)

        return {
            "setting": self.setting_name,
            "generation_family": "candidate-wise conditional Bernoulli",
            "q_semantics": "candidate_wise_inclusion_probability",
            "q_definition": "Q[i,j]=P(j in complementary_set | Y=i)",
            "num_samples": self.num_samples,
            "num_classes": int(self.num_classes),
            "seed": int(self.seed),
            "conditional_candidate_independence": True,
            "native_bmcl_bernoulli_model": True,
            "q_row_sums_expected_set_size": row_sums.tolist(),
            "expected_set_size_macro": float(row_sums.mean()),
            "expected_empty_rate_by_class": empty_by_class.tolist(),
            "expected_empty_rate_macro": float(empty_by_class.mean()),
            "empirical_mean_set_size": self.empirical_mean_set_size,
            "empirical_empty_rate": self.empirical_empty_rate,
            "q_row_normalized": False,
        }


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


def validate_candidate_q(
    q_true: np.ndarray | torch.Tensor,
    *,
    num_classes: int,
    atol: float = 1e-12,
) -> np.ndarray:

    if isinstance(q_true, torch.Tensor):
        q_true = q_true.detach().cpu().numpy()

    q = np.asarray(q_true, dtype=np.float64)
    k = int(num_classes)

    if q.shape != (k, k):
        raise ValueError(
            f"Q must have shape [{k},{k}], got {q.shape}."
        )
    if not np.all(np.isfinite(q)):
        raise ValueError("Q contains NaN or infinite values.")
    if np.any(q < -atol) or np.any(q > 1.0 + atol):
        raise ValueError("Every Q entry must lie in [0,1].")
    if not np.allclose(np.diag(q), 0.0, atol=atol, rtol=0.0):
        raise ValueError("BMCL requires Q[i,i] = 0 for every class i.")


    q = np.clip(q, 0.0, 1.0)
    np.fill_diagonal(q, 0.0)
    return np.ascontiguousarray(q, dtype=np.float64)


def generate_candidate_bernoulli(
    targets: Sequence[int] | np.ndarray | torch.Tensor,
    sample_indices: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    q_true: np.ndarray | torch.Tensor,
    num_classes: int,
    seed: int,
    setting_name: str,
) -> CandidateBernoulliResult:

    if num_classes <= 1:
        raise ValueError("num_classes must be > 1.")

    y_all = _to_numpy_1d(targets, name="targets")
    indices = _to_numpy_1d(sample_indices, name="sample_indices")

    if indices.size == 0:
        raise ValueError("sample_indices is empty.")
    if np.any(indices < 0) or np.any(indices >= y_all.size):
        raise IndexError("sample_indices contains an out-of-range index.")
    if np.unique(indices).size != indices.size:
        raise ValueError("sample_indices contains duplicate indices.")

    k = int(num_classes)
    q = validate_candidate_q(q_true, num_classes=k)
    true_labels = y_all[indices]

    if np.any(true_labels < 0) or np.any(true_labels >= k):
        raise ValueError("true labels must lie in [0,K-1].")

    probabilities = q[true_labels]
    rng = np.random.default_rng(seed)
    weak_labels = (
        rng.random(probabilities.shape) < probabilities
    ).astype(np.uint8)


    weak_labels[np.arange(indices.size), true_labels] = 0

    if np.any(weak_labels[np.arange(indices.size), true_labels] != 0):
        raise RuntimeError("Generator emitted a true class as complementary.")

    return CandidateBernoulliResult(
        sample_indices=indices.copy(),
        true_labels=true_labels.astype(np.int64, copy=True),
        weak_labels=np.ascontiguousarray(weak_labels),
        q_true=q,
        num_classes=k,
        seed=int(seed),
        setting_name=str(setting_name),
    )
