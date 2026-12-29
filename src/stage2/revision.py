from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def validate_gamma(gamma: float) -> float:
    gamma = float(gamma)
    if not math.isfinite(gamma) or not 0 <= gamma < 1:
        raise ValueError("gamma must lie in [0,1).")
    return gamma


def validate_epsilon(epsilon: float) -> float:
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or not 0 <= epsilon < .5:
        raise ValueError("q-epsilon must lie in [0,0.5).")
    return epsilon


def restricted_log_softmax(logits: torch.Tensor, gamma: float = 0.0) -> torch.Tensor:

    gamma = validate_gamma(gamma)
    log_h = F.log_softmax(logits, dim=1)
    if gamma == 0:
        return log_h
    return torch.logaddexp(log_h + math.log1p(-gamma),
                           torch.full_like(log_h, math.log(gamma / logits.shape[1])))


def add_revision_args(parser):
    parser.add_argument("--gamma", type=validate_gamma, default=0.001,
                        help="Uniform posterior mixture; zero reproduces the original predictor.")
    parser.add_argument("--q-epsilon", type=validate_epsilon, default=1e-6,
                        help="Clip estimated off-diagonals only; zero preserves legacy Q.")


def revision_config(args):
    gamma = validate_gamma(getattr(args, "gamma", 0.0))
    epsilon = validate_epsilon(getattr(args, "q_epsilon", 0.0))
    return {"gamma": gamma, "q_epsilon": epsilon,
            "posterior_output": "uniform_mixture" if gamma else "softmax"}


def prepare_training_q(q, *, q_source: str, epsilon: float = 0.0):

    epsilon = validate_epsilon(epsilon)
    if q_source not in ("estimated", "oracle"):
        raise ValueError("Unknown Q source.")
    raw = np.asarray(q)
    if (raw.ndim != 2 or raw.shape[0] != raw.shape[1] or raw.shape[0] < 2
            or not np.issubdtype(raw.dtype, np.floating)
            or not np.all(np.isfinite(raw)) or np.any(raw < 0) or np.any(raw > 1)
            or np.any(np.diag(raw) != 0)):
        raise ValueError("Invalid raw Q matrix.")
    original = np.ascontiguousarray(raw, dtype=np.float32)
    used = original.copy()
    off = ~np.eye(len(used), dtype=bool)
    if q_source == "estimated" and epsilon > 0:

        lo, hi = np.float32(epsilon), np.float32(1-epsilon)
        if float(lo) < epsilon:
            lo = np.nextafter(lo, np.float32(np.inf))
        if float(hi) > 1-epsilon:
            hi = np.nextafter(hi, np.float32(-np.inf))
        if not 0 < lo <= hi < 1:
            raise ValueError("q-epsilon has no admissible float32 interval.")
        used[off] = np.clip(used[off], lo, hi)
    delta = used.astype(np.float64) - original.astype(np.float64)
    metadata = {
        "q_projection_applied": bool(q_source == "estimated" and epsilon > 0),
        "q_projection_changed_entries": int(np.count_nonzero(delta)),
        "q_projection_frobenius": float(np.linalg.norm(delta)),
        "q_raw_to_used_frobenius": float(np.linalg.norm(used.astype(np.float64)-raw.astype(np.float64))),
        "q_projection_max_abs": float(np.max(np.abs(delta))),
        "Q_used_offdiag_min": float(used[off].min()),
        "Q_used_offdiag_max": float(used[off].max()),
        "Q_used_array_sha256": hashlib.sha256(used.tobytes()).hexdigest(),
        "Q_used_dtype": str(used.dtype),
    }
    return used, metadata


def save_training_q(folder: Path, q, *, q_source: str, epsilon: float = 0.0):
    used, metadata = prepare_training_q(q, q_source=q_source, epsilon=epsilon)
    path = Path(folder) / "Q_used.npy"
    np.save(path, used, allow_pickle=False)
    metadata.update({"Q_used_path": str(path.resolve()),
                     "Q_used_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return used, metadata


def check_revision_provenance(config: dict, run: dict, checkpoint: dict | None = None):

    for key in ("gamma", "q_epsilon"):
        if config.get(key, 0.0) != run.get(key, 0.0):
            raise ValueError(f"Experiment/trial revision mismatch: {key}.")
        if checkpoint is not None and run.get(key, 0.0) != checkpoint.get(key, 0.0):
            raise ValueError(f"Trial/checkpoint revision mismatch: {key}.")
    if checkpoint is not None and run.get("Q_used_array_sha256") != checkpoint.get("Q_used_array_sha256"):
        raise ValueError("Trial/checkpoint Q_used mismatch.")


def verify_saved_training_q(folder: Path, run: dict, *, raw_q=None):

    path = Path(folder) / "Q_used.npy"
    if "Q_used_array_sha256" not in run:
        if run.get("gamma", 0.0) or run.get("q_epsilon", 0.0):
            raise ValueError("Missing revised Q_used provenance.")
        return None
    if hashlib.sha256(path.read_bytes()).hexdigest() != run.get("Q_used_file_sha256"):
        raise ValueError("Q_used file hash mismatch.")
    q = np.load(path, allow_pickle=False)
    if (q.dtype != np.float32 or q.ndim != 2 or q.shape[0] != q.shape[1]
            or not np.all(np.isfinite(q)) or np.any(q < 0) or np.any(q > 1)
            or np.any(np.diag(q) != 0)):
        raise ValueError("Invalid persisted Q_used.")
    if hashlib.sha256(np.ascontiguousarray(q).tobytes()).hexdigest() != run["Q_used_array_sha256"]:
        raise ValueError("Q_used array hash mismatch.")
    if run.get("q_source", "estimated") == "estimated" and run.get("q_epsilon", 0.0):
        off = q[~np.eye(len(q), dtype=bool)].astype(np.float64)
        epsilon = validate_epsilon(run["q_epsilon"])
        if np.any(off < epsilon) or np.any(off > 1-epsilon):
            raise ValueError("Q_used violates the protected interval.")
    if raw_q is not None:
        expected, _ = prepare_training_q(raw_q, q_source=run.get("q_source", "estimated"),
                                         epsilon=run.get("q_epsilon", 0.0))
        if not np.array_equal(q, expected):
            raise ValueError("Q_used does not match the declared source/projection.")
    return q
