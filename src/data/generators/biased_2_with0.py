from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .biased_2_common import (
    DEFAULT_EXPECTED_SET_SIZE,
    DEFAULT_Q_STRUCTURE_SEED,
    FOUR_TIER_BASE_WEIGHTS,
    FOUR_TIER_NAMES,
    MAX_CANDIDATE_PROBABILITY,
    balanced_group_sizes,
    four_tier_probabilities,
    gram_diagnostics,
)
from .candidate_bernoulli import (
    CandidateBernoulliResult,
    generate_candidate_bernoulli,
    validate_candidate_q,
)


MAX_ACTIVE_CANDIDATES = 5


@dataclass(frozen=True)
class Biased2With0Result:
    base: CandidateBernoulliResult
    q_structure_seed: int
    expected_set_size_target: float
    active_count: int
    zero_count: int
    group_sizes: tuple[int, int, int, int]
    group_probabilities: tuple[float, float, float, float]
    tier_tempering_alpha: float

    @property
    def sample_indices(self) -> np.ndarray:
        return self.base.sample_indices

    @property
    def true_labels(self) -> np.ndarray:
        return self.base.true_labels

    @property
    def weak_labels(self) -> np.ndarray:
        return self.base.weak_labels

    @property
    def q_true(self) -> np.ndarray:
        return self.base.q_true

    @property
    def num_classes(self) -> int:
        return self.base.num_classes

    @property
    def seed(self) -> int:
        return self.base.seed

    def metadata(self) -> dict:
        meta = self.base.metadata()
        k = self.num_classes
        offdiag_mask = ~np.eye(k, dtype=bool)
        offdiag = self.q_true[offdiag_mask]
        positive = offdiag[offdiag > 0.0]
        diagnostics = gram_diagnostics(self.q_true)
        meta.update(
            {
                "setting": "biased_2_with0",
                "construction": (
                    "four-tier sparse BMCL Q with structural zeros, fixed "
                    "expected set size, and capped active probabilities"
                ),
                "q_structure_seed": int(self.q_structure_seed),
                "q_fixed_across_weak_realizations": True,
                "tier_names": list(FOUR_TIER_NAMES),
                "tier_base_weights": FOUR_TIER_BASE_WEIGHTS.tolist(),
                "tier_tempering_alpha": float(self.tier_tempering_alpha),
                "max_active_probability_cap": float(MAX_CANDIDATE_PROBABILITY),
                "active_count_per_row": int(self.active_count),
                "active_support_construction": "seeded_balanced_class_cycle",
                "active_rows_per_candidate": int(self.active_count),
                "structural_zero_count_per_row": int(self.zero_count),
                "group_sizes_per_row": list(self.group_sizes),
                "candidate_probability_by_tier": list(self.group_probabilities),
                "expected_set_size_target": float(
                    self.expected_set_size_target
                ),
                "without0": False,
                "with0": True,
                "has_structural_zeros": bool(np.any(offdiag == 0.0)),
                "all_active_q_strictly_positive": bool(np.all(positive > 0.0)),
                "min_positive_off_diagonal_q": float(positive.min()),
                "max_off_diagonal_q": float(offdiag.max()),
                "empty_sets_rejected_or_resampled": False,
                "q_row_normalized": False,
                **diagnostics,
            }
        )
        return meta


def _active_count(num_classes: int) -> int:
    k = int(num_classes)
    if k < 6:
        raise ValueError(
            "biased_2_with0 four-tier construction requires K>=6 so four "
            "non-zero tiers and at least one structural zero can coexist."
        )
    return min(MAX_ACTIVE_CANDIDATES, k - 2)


def _construction(
    num_classes: int,
    expected_set_size: float,
) -> tuple[int, tuple[int, int, int, int], np.ndarray, float]:
    active_count = _active_count(num_classes)
    sizes = balanced_group_sizes(active_count, 4)
    probs, alpha = four_tier_probabilities(
        sizes,
        expected_set_size=expected_set_size,
        max_probability=MAX_CANDIDATE_PROBABILITY,
    )
    return active_count, sizes, probs, alpha


def build_biased2_with0_q(
    num_classes: int,
    *,
    q_structure_seed: int = DEFAULT_Q_STRUCTURE_SEED,
    expected_set_size: float = DEFAULT_EXPECTED_SET_SIZE,
    require_full_row_rank: bool = True,
) -> np.ndarray:


    k = int(num_classes)
    active_count, sizes, tier_probs, _ = _construction(
        k,
        expected_set_size,
    )

    rng = np.random.default_rng(int(q_structure_seed))
    q_true = np.zeros((k, k), dtype=np.float64)


    class_cycle = rng.permutation(np.arange(k, dtype=np.int64))
    cycle_position = np.empty(k, dtype=np.int64)
    cycle_position[class_cycle] = np.arange(k, dtype=np.int64)

    for true_class in range(k):
        position = int(cycle_position[true_class])
        active = np.asarray(
            [
                class_cycle[(position + offset) % k]
                for offset in range(1, active_count + 1)
            ],
            dtype=np.int64,
        )

        active = rng.permutation(active)

        start = 0
        for group_size, probability in zip(sizes, tier_probs.tolist()):
            stop = start + int(group_size)
            q_true[true_class, active[start:stop]] = float(probability)
            start = stop

        if start != active_count:
            raise RuntimeError("Not all active classes were assigned to a tier.")

    q_true = validate_candidate_q(q_true, num_classes=k)
    offdiag_mask = ~np.eye(k, dtype=bool)
    offdiag = q_true[offdiag_mask]

    if not np.any(offdiag == 0.0):
        raise RuntimeError("with0 requires structural-zero off-diagonal entries.")
    if np.any(offdiag < 0.0):
        raise RuntimeError("Q contains a negative probability.")
    if np.any(offdiag > MAX_CANDIDATE_PROBABILITY + 1e-12):
        raise RuntimeError("with0 active probability exceeded the frozen cap.")
    if not np.allclose(
        q_true.sum(axis=1),
        float(expected_set_size),
        atol=1e-12,
        rtol=0.0,
    ):
        raise RuntimeError("Q row sums do not match the expected set size.")

    positive_per_row = np.count_nonzero(q_true > 0.0, axis=1)
    if not np.all(positive_per_row == active_count):
        raise RuntimeError("with0 active-support size changed across rows.")

    positive_per_candidate = np.count_nonzero(q_true > 0.0, axis=0)
    if not np.all(positive_per_candidate == active_count):
        raise RuntimeError(
            "with0 balanced-support invariant failed: every candidate class "
            "must be active in exactly L(K) true-class rows."
        )

    diagnostics = gram_diagnostics(q_true)
    if require_full_row_rank and not diagnostics["T_full_row_rank"]:
        raise RuntimeError(
            "The frozen biased_2_with0 Q is not identifiable under the BMCL "
            "set model: T(Q) is not full row rank. Change the benchmark "
            "Q-structure definition explicitly rather than silently retrying."
        )

    return np.ascontiguousarray(q_true, dtype=np.float64)


def generate_biased2_with0(
    targets,
    sample_indices,
    *,
    num_classes: int,
    weak_seed: int,
    q_structure_seed: int = DEFAULT_Q_STRUCTURE_SEED,
    expected_set_size: float = DEFAULT_EXPECTED_SET_SIZE,
) -> Biased2With0Result:
    active_count, sizes, tier_probs, alpha = _construction(
        num_classes,
        expected_set_size,
    )
    q_true = build_biased2_with0_q(
        num_classes,
        q_structure_seed=q_structure_seed,
        expected_set_size=expected_set_size,
        require_full_row_rank=True,
    )

    base = generate_candidate_bernoulli(
        targets,
        sample_indices,
        q_true=q_true,
        num_classes=num_classes,
        seed=weak_seed,
        setting_name="biased_2_with0",
    )

    return Biased2With0Result(
        base=base,
        q_structure_seed=int(q_structure_seed),
        expected_set_size_target=float(expected_set_size),
        active_count=int(active_count),
        zero_count=int(num_classes - 1 - active_count),
        group_sizes=sizes,
        group_probabilities=tuple(float(x) for x in tier_probs.tolist()),
        tier_tempering_alpha=float(alpha),
    )
