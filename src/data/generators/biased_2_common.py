from __future__ import annotations

import numpy as np


FOUR_TIER_NAMES = ("very_high", "high", "medium", "low")
FOUR_TIER_BASE_WEIGHTS = np.asarray([1.3, 1.1, 0.9, 0.7], dtype=np.float64)


DEFAULT_Q_STRUCTURE_SEED = 0
DEFAULT_EXPECTED_SET_SIZE = 2.3
MAX_CANDIDATE_PROBABILITY = 0.6


def balanced_group_sizes(total_items: int, num_groups: int = 4) -> tuple[int, ...]:

    total = int(total_items)
    groups = int(num_groups)
    if groups <= 0:
        raise ValueError("num_groups must be positive.")
    if total < groups:
        raise ValueError(
            f"Need at least {groups} items for {groups} non-empty groups; "
            f"got {total}."
        )

    quotient, remainder = divmod(total, groups)
    sizes = tuple(
        quotient + (1 if group_index < remainder else 0)
        for group_index in range(groups)
    )
    if sum(sizes) != total or any(size <= 0 for size in sizes):
        raise RuntimeError("Invalid balanced group-size construction.")
    return sizes


def four_tier_probabilities(
    group_sizes: tuple[int, ...],
    *,
    expected_set_size: float = DEFAULT_EXPECTED_SET_SIZE,
    max_probability: float | None = None,
) -> tuple[np.ndarray, float]:


    sizes = np.asarray(group_sizes, dtype=np.float64)
    if sizes.shape != (4,):
        raise ValueError("Four-tier construction requires exactly four groups.")
    if np.any(sizes <= 0):
        raise ValueError("Every four-tier group must be non-empty.")

    m = float(expected_set_size)
    if not np.isfinite(m) or m <= 0.0:
        raise ValueError("expected_set_size must be finite and positive.")
    if m > float(sizes.sum()):
        raise ValueError(
            "expected_set_size cannot exceed the number of active candidates."
        )

    def probs(alpha: float) -> np.ndarray:
        weights = 1.0 + float(alpha) * (FOUR_TIER_BASE_WEIGHTS - 1.0)
        scale = m / float(np.dot(sizes, weights))
        return scale * weights

    alpha = 1.0
    probabilities = probs(alpha)

    if max_probability is not None:
        cap = float(max_probability)
        if not np.isfinite(cap) or not 0.0 < cap <= 1.0:
            raise ValueError("max_probability must lie in (0,1].")

        uniform_probabilities = probs(0.0)
        if float(uniform_probabilities.max()) > cap + 1e-12:
            raise ValueError(
                "The requested expected set size and active support require a "
                "candidate probability above the configured cap even after "
                "fully tempering the tier weights."
            )

        if float(probabilities.max()) > cap:
            lo, hi = 0.0, 1.0
            for _ in range(80):
                mid = (lo + hi) / 2.0
                if float(probs(mid).max()) <= cap:
                    lo = mid
                else:
                    hi = mid
            alpha = lo
            probabilities = probs(alpha)

    if np.any(probabilities <= 0.0) or np.any(probabilities > 1.0 + 1e-12):
        raise RuntimeError("Four-tier construction produced invalid probabilities.")
    if not np.isclose(
        float(np.dot(sizes, probabilities)),
        m,
        atol=1e-12,
        rtol=0.0,
    ):
        raise RuntimeError("Four-tier probabilities do not match the target row sum.")

    return np.ascontiguousarray(probabilities, dtype=np.float64), float(alpha)


def bernoulli_product_gram(q_true: np.ndarray) -> np.ndarray:


    q = np.asarray(q_true, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] != q.shape[1]:
        raise ValueError("q_true must be a square matrix.")

    k = q.shape[0]
    gram = np.empty((k, k), dtype=np.float64)
    for a in range(k):
        qa = q[a]
        for b in range(a, k):
            qb = q[b]
            value = float(np.prod(qa * qb + (1.0 - qa) * (1.0 - qb)))
            gram[a, b] = value
            gram[b, a] = value
    return gram


def gram_diagnostics(q_true: np.ndarray) -> dict:

    gram = bernoulli_product_gram(q_true)
    eigvals = np.linalg.eigvalsh(gram)
    rank = int(np.linalg.matrix_rank(gram))
    lambda_min = float(eigvals[0])
    lambda_max = float(eigvals[-1])
    condition_number = (
        float(lambda_max / lambda_min)
        if lambda_min > 0.0
        else float("inf")
    )
    return {
        "gram_rank": rank,
        "gram_lambda_min": lambda_min,
        "gram_lambda_max": lambda_max,
        "gram_condition_number": condition_number,
        "T_full_row_rank": bool(rank == gram.shape[0]),
    }
