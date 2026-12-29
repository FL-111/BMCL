from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .balance import balance_by_min_count
from .datasets import available_datasets, get_dataset_spec, get_targets, load_dataset
from .generators.biased_2_common import (
    DEFAULT_EXPECTED_SET_SIZE as B2_DEFAULT_EXPECTED_SET_SIZE,
    DEFAULT_Q_STRUCTURE_SEED as B2_DEFAULT_Q_STRUCTURE_SEED,
)
from .generators.biased_2_with0 import generate_biased2_with0
from .generators.biased_2_without0 import generate_biased2_without0
from .splits import split_balanced_pool


SETTINGS = ("biased_2_without0", "biased_2_with0")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare paired weak-label realizations shared by Ours and all "
            "applicable baselines within each repeated trial."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=available_datasets(),
    )
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--setting", required=True, choices=SETTINGS)
    parser.add_argument("--output-dir", required=True)

    parser.add_argument("--anchor-per-class", type=int, default=10)
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.10,
        help=(
            "Fraction of the ENTIRE class-balanced training pool randomly held "
            "out as validation before clean anchors are selected."
        ),
    )


    parser.add_argument("--balance-seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--weak-seed", type=int, default=0)
    parser.add_argument(
        "--realizations",
        type=int,
        default=1,
        help=(
            "Number of independently sampled weak-label realizations to store "
            "for the same frozen balance/split/anchor/Q configuration. Main "
            "repeated experiments should set this equal to the number of trials."
        ),
    )
    parser.add_argument(
        "--weak-seed-step",
        type=int,
        default=1,
        help="Seed increment between consecutive weak-label realizations.",
    )

    parser.add_argument(
        "--b2-q-structure-seed",
        type=int,
        default=B2_DEFAULT_Q_STRUCTURE_SEED,
        help=(
            "Seed used once to construct the frozen four-tier class structure "
            "for formal Biased-2 settings. It is separate from weak-realization "
            "seeds and stays fixed across repeated trials."
        ),
    )
    parser.add_argument(
        "--no-download",
        dest="download",
        action="store_false",
    )
    parser.set_defaults(download=True)
    parser.add_argument("--overwrite", action="store_true")

    return parser


def _prepare_output_dir(path: Path, *, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Output directory is not empty: {path}. "
                "Use --overwrite only when replacement is intentional."
            )
        shutil.rmtree(path)

    path.mkdir(parents=True, exist_ok=True)


def _sha256_array(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _source_control_metadata() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]

    def run_git(*args: str):
        try:
            return subprocess.run(
                ["git", *args],
                cwd=root,
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            return None

    head = run_git("rev-parse", "HEAD")
    branch = run_git("rev-parse", "--abbrev-ref", "HEAD")
    dirty = run_git("diff", "--quiet", "HEAD", "--")
    ok = head is not None and head.returncode == 0
    return {
        "git_available": ok,
        "git_commit": head.stdout.strip() if ok else None,
        "git_branch": (
            branch.stdout.strip()
            if branch is not None and branch.returncode == 0
            else None
        ),
        "git_dirty_tracked": (
            dirty.returncode != 0
            if ok and dirty is not None
            else None
        ),
    }


def _generate_realization(
    *,
    setting: str,
    targets: np.ndarray,
    weak_indices: np.ndarray,
    num_classes: int,
    weak_seed: int,
    b2_q_structure_seed: int,
    b2_expected_set_size: float,
):
    if setting == "biased_2_without0":
        return generate_biased2_without0(
            targets,
            weak_indices,
            num_classes=num_classes,
            weak_seed=weak_seed,
            q_structure_seed=b2_q_structure_seed,
            expected_set_size=b2_expected_set_size,
        )

    if setting == "biased_2_with0":
        return generate_biased2_with0(
            targets,
            weak_indices,
            num_classes=num_classes,
            weak_seed=weak_seed,
            q_structure_seed=b2_q_structure_seed,
            expected_set_size=b2_expected_set_size,
        )

    raise RuntimeError(f"Unhandled setting: {setting}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.anchor_per_class <= 0:
        parser.error("--anchor-per-class must be > 0.")
    if not 0.0 < args.val_ratio < 1.0:
        parser.error("--val-ratio must lie in (0,1).")
    if args.realizations <= 0:
        parser.error("--realizations must be > 0.")
    if args.weak_seed_step <= 0:
        parser.error("--weak-seed-step must be > 0.")
    if args.b2_q_structure_seed < 0:
        parser.error("--b2-q-structure-seed must be >= 0.")
    output_dir = Path(args.output_dir)
    _prepare_output_dir(output_dir, overwrite=args.overwrite)


    train_dataset = load_dataset(
        args.dataset,
        root=args.data_root,
        split="train",
        view="eval",
        download=args.download,
        normalization="none",
        augmentation="none",
    )

    spec = get_dataset_spec(args.dataset)
    targets = get_targets(train_dataset)


    balance = balance_by_min_count(
        targets,
        seed=args.balance_seed,
        expected_num_classes=spec.num_classes,
    )


    split = split_balanced_pool(
        targets,
        balance.selected_indices,
        anchor_per_class=args.anchor_per_class,
        val_ratio=args.val_ratio,
        seed=args.split_seed,
    )


    weak_indices = np.concatenate(
        [split.train_indices, split.val_indices]
    ).astype(np.int64, copy=False)

    n_train = split.train_indices.size
    shared_arrays = {
        "balanced_indices": np.ascontiguousarray(
            balance.selected_indices, dtype=np.int64
        ),
        "train_indices": np.ascontiguousarray(split.train_indices, dtype=np.int64),
        "val_indices": np.ascontiguousarray(split.val_indices, dtype=np.int64),
        "anchor_indices": np.ascontiguousarray(
            split.anchor_indices, dtype=np.int64
        ),
    }

    for name, array in shared_arrays.items():
        np.save(output_dir / f"{name}.npy", array)

    weak_realizations: list[dict[str, Any]] = []
    q_true: np.ndarray | None = None
    aggregate_sizes: list[np.ndarray] = []
    generator_records: list[dict[str, Any]] = []

    for realization_index in range(1, args.realizations + 1):
        realization_seed = int(
            args.weak_seed + (realization_index - 1) * args.weak_seed_step
        )
        result = _generate_realization(
            setting=args.setting,
            targets=targets,
            weak_indices=weak_indices,
            num_classes=spec.num_classes,
            weak_seed=realization_seed,
            b2_q_structure_seed=args.b2_q_structure_seed,
            b2_expected_set_size=B2_DEFAULT_EXPECTED_SET_SIZE,
        )

        if not np.array_equal(result.sample_indices, weak_indices):
            raise RuntimeError(
                "Generator changed the requested sample order; prepared weak "
                "labels would no longer align with indices."
            )

        weak_train = np.ascontiguousarray(
            result.weak_labels[:n_train], dtype=np.uint8
        )
        weak_val = np.ascontiguousarray(
            result.weak_labels[n_train:], dtype=np.uint8
        )
        if weak_train.shape != (split.total_train, spec.num_classes):
            raise RuntimeError("weak_train has an unexpected shape.")
        if weak_val.shape != (split.total_val, spec.num_classes):
            raise RuntimeError("weak_val has an unexpected shape.")

        train_y = targets[split.train_indices]
        val_y = targets[split.val_indices]
        if np.any(weak_train[np.arange(split.total_train), train_y] != 0):
            raise RuntimeError("weak_train contains a true class as complementary.")
        if np.any(weak_val[np.arange(split.total_val), val_y] != 0):
            raise RuntimeError("weak_val contains a true class as complementary.")

        current_q = np.ascontiguousarray(result.q_true, dtype=np.float64)
        if q_true is None:
            q_true = current_q
        elif not np.array_equal(q_true, current_q):
            raise RuntimeError(
                "Q_true changed across weak-label realizations. Repeated trials "
                "must resample observations from one fixed weak-label mechanism."
            )

        if realization_index == 1:
            train_name = "weak_train.npy"
            val_name = "weak_val.npy"
        else:
            train_name = f"weak_train_r{realization_index:02d}.npy"
            val_name = f"weak_val_r{realization_index:02d}.npy"
        np.save(output_dir / train_name, weak_train)
        np.save(output_dir / val_name, weak_val)

        all_weak = np.concatenate([weak_train, weak_val], axis=0)
        set_sizes = all_weak.sum(axis=1)
        aggregate_sizes.append(set_sizes)
        unique_sizes, size_counts = np.unique(set_sizes, return_counts=True)
        generator_metadata = result.metadata()
        generator_records.append(generator_metadata)
        weak_realizations.append(
            {
                "realization_index": int(realization_index),
                "weak_seed": realization_seed,
                "weak_train_file": train_name,
                "weak_val_file": val_name,
                "weak_train_sha256": _sha256_array(weak_train),
                "weak_val_sha256": _sha256_array(weak_val),
                "mean_set_size_realized": float(set_sizes.mean()),
                "empty_rate_realized": float(np.mean(set_sizes == 0)),
                "set_size_histogram": {
                    str(int(size)): int(count)
                    for size, count in zip(
                        unique_sizes.tolist(), size_counts.tolist()
                    )
                },
            }
        )

    if q_true is None:
        raise RuntimeError("No weak-label realization was generated.")
    np.save(output_dir / "Q_true.npy", q_true)

    all_sizes = np.concatenate(aggregate_sizes)
    agg_unique, agg_counts = np.unique(all_sizes, return_counts=True)
    files: dict[str, dict[str, Any]] = {
        f"{name}.npy": {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "sha256": _sha256_array(array),
        }
        for name, array in shared_arrays.items()
    }
    files["Q_true.npy"] = {
        "shape": list(q_true.shape),
        "dtype": str(q_true.dtype),
        "sha256": _sha256_array(q_true),
    }
    for record in weak_realizations:
        for role in ("train", "val"):
            filename = record[f"weak_{role}_file"]
            array = np.load(output_dir / filename, allow_pickle=False)
            files[filename] = {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "sha256": record[f"weak_{role}_sha256"],
            }

    metadata = {
        "format_version": 3,
        "dataset": args.dataset,
        "num_classes": int(spec.num_classes),
        "setting": args.setting,
        "preparation_environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "source_control": _source_control_metadata(),
        "official_test_loaded": False,
        "ordinary_labels_role": "synthetic_construction_only",
        "Q_true_role": "synthetic_construction_and_diagnostic_only",
        "anchor_role": "clean_Q_estimation_only",
        "weak_target_format": "multi_hot_binary_N_by_K",
        "weak_target_semantics": "1 iff candidate class is in complementary set",
        "split_protocol": (
            "class_balance_then_global_random_validation_then_classwise_anchors"
        ),
        "repeated_trial_protocol": (
            "fixed_balance_split_anchor_and_Q_resample_weak_labels_per_trial"
        ),
        "balanced_total": int(balance.total_balanced),
        "balanced_per_class": int(balance.n_min),
        "train_size": int(split.total_train),
        "val_size": int(split.total_val),
        "anchor_size": int(split.total_anchor),
        "val_ratio_requested": float(args.val_ratio),
        "val_ratio_realized": float(split.val_ratio_realized),
        "anchor_per_class": int(args.anchor_per_class),
        "train_class_counts": {
            str(cls): int(count) for cls, count in split.train_counts.items()
        },
        "val_class_counts": {
            str(cls): int(count) for cls, count in split.val_counts.items()
        },
        "anchor_class_counts": {
            str(cls): int(count) for cls, count in split.anchor_counts.items()
        },
        "balance_seed": int(args.balance_seed),
        "split_seed": int(args.split_seed),
        "weak_seed": int(args.weak_seed),
        "weak_seed_base": int(args.weak_seed),
        "weak_seed_step": int(args.weak_seed_step),
        "weak_realization_count": int(args.realizations),
        "weak_realizations": weak_realizations,
        "mean_set_size_realized": float(all_sizes.mean()),
        "empty_rate_realized": float(np.mean(all_sizes == 0)),
        "set_size_histogram": {
            str(int(size)): int(count)
            for size, count in zip(agg_unique.tolist(), agg_counts.tolist())
        },
        "generator": generator_records[0],
        "generator_realizations": generator_records,
        "files": files,
        "fairness_rule": (
            "For trial r, reuse the exact same weak realization r for Ours and "
            "every applicable baseline. Across trials, resample only weak labels "
            "and optimization randomness while keeping balance/split/anchors/Q fixed."
        ),
    }

    if args.setting in {"biased_2_without0", "biased_2_with0"}:
        protocol_key = f"{args.setting}_protocol"
        metadata[protocol_key] = {
            "q_structure_seed": int(args.b2_q_structure_seed),
            "q_semantics": "candidate_wise_inclusion_probability",
            "generation_family": "candidate-wise conditional Bernoulli",
            "expected_set_size_target": float(B2_DEFAULT_EXPECTED_SET_SIZE),
            "expected_set_size_is_formal_constant": True,
            "tier_base_weights": [1.3, 1.1, 0.9, 0.7],
            "tier_count": 4,
            "max_candidate_probability_cap": 0.6,
            "q_fixed_across_realizations": True,
            "weak_realization_seed_varies": True,
            "conditional_candidate_independence": True,
            "empty_set_policy": "keep; never reject or resample",
            "row_normalization": False,
        }
        if args.setting == "biased_2_with0":
            metadata[protocol_key].update(
                {
                    "active_support_rule": "min(5,K-2)",
                    "active_support_construction": "seeded_balanced_class_cycle",
                    "global_candidate_coverage": "exactly_L_active_rows_per_candidate",
                    "max_active_probability_cap": 0.6,
                    "has_structural_offdiagonal_zeros": True,
                    "identifiability_check": "rank(T)=rank(G)=K",
                }
            )

    _save_json(output_dir / "metadata.json", metadata)

    print("Prepared weak-data realizations:")
    print(f"  dataset        : {args.dataset}")
    print(f"  setting        : {args.setting}")
    print(f"  balanced total : {balance.total_balanced}")
    print(f"  balanced/class : {balance.n_min}")
    print(f"  val requested  : {args.val_ratio:.4%} of balanced pool")
    print(f"  val realized   : {split.val_ratio_realized:.4%}")
    print(f"  train / val    : {split.total_train} / {split.total_val}")
    print(f"  anchors        : {split.total_anchor}")
    print(f"  anchors/class  : {args.anchor_per_class}")
    print(f"  val class cnts : {split.val_counts}")
    print(f"  realizations   : {args.realizations}")
    print(f"  weak seeds     : {[r['weak_seed'] for r in weak_realizations]}")
    print(f"  mean set size  : {all_sizes.mean():.6f} (aggregate)")
    print(f"  empty rate     : {np.mean(all_sizes == 0):.6f} (aggregate)")
    print(f"  output         : {output_dir}")
    print("  official test  : NOT loaded")


if __name__ == "__main__":
    main()
