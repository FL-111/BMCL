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


@dataclass(frozen=True)
class Biased2Without0Result:
    base: CandidateBernoulliResult
    q_structure_seed: int
    expected_set_size_target: float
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
        offdiag = self.q_true[~np.eye(self.num_classes, dtype=bool)]
        meta.update(
            {
                "setting": "biased_2_without0",
                "construction": (
                    "four-tier dense BMCL Q with relative weights "
                    "1.3:1.1:0.9:0.7 and fixed expected set size"
                ),
                "q_structure_seed": int(self.q_structure_seed),
                "q_fixed_across_weak_realizations": True,
                "tier_names": list(FOUR_TIER_NAMES),
                "tier_base_weights": FOUR_TIER_BASE_WEIGHTS.tolist(),
                "group_sizes_per_row": list(self.group_sizes),
                "candidate_probability_by_tier": list(self.group_probabilities),
                "tier_tempering_alpha": float(self.tier_tempering_alpha),
                "max_candidate_probability_cap": float(
                    _candidate_probability_cap(self.num_classes, self.expected_set_size_target)
                ),
                "expected_set_size_target": float(
                    self.expected_set_size_target
                ),
                "without0": True,
                "with0": False,
                "all_off_diagonal_q_strictly_positive": bool(
                    np.all(offdiag > 0.0)
                ),
                "structural_zero_count_per_row": 0,
                "min_off_diagonal_q": float(offdiag.min()),
                "max_off_diagonal_q": float(offdiag.max()),
                "empty_sets_rejected_or_resampled": False,
                "q_row_normalized": False,
                **gram_diagnostics(self.q_true),
            }
        )
        return meta


def _candidate_probability_cap(num_classes: int, expected_set_size: float) -> float:
    return MAX_CANDIDATE_PROBABILITY


def _construction(
    num_classes: int,
    expected_set_size: float,
) -> tuple[tuple[int, int, int, int], np.ndarray, float]:
    k = int(num_classes)
    if k < 5:
        raise ValueError(
            "biased_2_without0 four-tier construction requires K>=5."
        )
    sizes = balanced_group_sizes(k - 1, 4)
    probs, alpha = four_tier_probabilities(
        sizes,
        expected_set_size=expected_set_size,
        max_probability=_candidate_probability_cap(k, expected_set_size),
    )
    return sizes, probs, alpha


def build_biased2_without0_q(
    num_classes: int,
    *,
    q_structure_seed: int = DEFAULT_Q_STRUCTURE_SEED,
    expected_set_size: float = DEFAULT_EXPECTED_SET_SIZE,
) -> np.ndarray:

    k = int(num_classes)
    sizes, tier_probs, _ = _construction(k, expected_set_size)

    rng = np.random.default_rng(int(q_structure_seed))
    q_true = np.zeros((k, k), dtype=np.float64)
    classes = np.arange(k, dtype=np.int64)

    for true_class in range(k):
        wrong_classes = classes[classes != true_class]
        permuted = rng.permutation(wrong_classes)

        start = 0
        for group_size, probability in zip(sizes, tier_probs.tolist()):
            stop = start + int(group_size)
            q_true[true_class, permuted[start:stop]] = float(probability)
            start = stop

        if start != k - 1:
            raise RuntimeError("Not all wrong classes were assigned to a tier.")

    q_true = validate_candidate_q(q_true, num_classes=k)
    offdiag = q_true[~np.eye(k, dtype=bool)]

    if not np.all(offdiag > 0.0):
        raise RuntimeError("without0 requires every off-diagonal Q entry > 0.")
    if not np.allclose(
        q_true.sum(axis=1),
        float(expected_set_size),
        atol=1e-12,
        rtol=0.0,
    ):
        raise RuntimeError("Q row sums do not match the expected set size.")

    return np.ascontiguousarray(q_true, dtype=np.float64)


def generate_biased2_without0(
    targets,
    sample_indices,
    *,
    num_classes: int,
    weak_seed: int,
    q_structure_seed: int = DEFAULT_Q_STRUCTURE_SEED,
    expected_set_size: float = DEFAULT_EXPECTED_SET_SIZE,
) -> Biased2Without0Result:
    sizes, tier_probs, alpha = _construction(
        num_classes,
        expected_set_size,
    )
    q_true = build_biased2_without0_q(
        num_classes,
        q_structure_seed=q_structure_seed,
        expected_set_size=expected_set_size,
    )

    base = generate_candidate_bernoulli(
        targets,
        sample_indices,
        q_true=q_true,
        num_classes=num_classes,
        seed=weak_seed,
        setting_name="biased_2_without0",
    )

    return Biased2Without0Result(
        base=base,
        q_structure_seed=int(q_structure_seed),
        expected_set_size_target=float(expected_set_size),
        group_sizes=sizes,
        group_probabilities=tuple(float(x) for x in tier_probs.tolist()),
        tier_tempering_alpha=float(alpha),
    )
