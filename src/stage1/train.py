from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import hashlib
import json
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

from ..data.datasets import WeakLabelDataset, get_dataset_spec, load_dataset, preprocessing_metadata
from ..models.model import available_models, build_model, count_trainable_parameters, get_model_spec
from .loss import Stage1BCELoss

REPRODUCIBILITY_POLICY = "strict_same_environment_deterministic"
TRIAL_PROTOCOL = "fixed_split_Q_resample_weak_labels_and_optimization_per_trial"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train repeated BMCL Stage-1 trials with paired independent weak-label realizations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--prepared-dir", required=True)
    p.add_argument("--data-root", default="./data")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--no-download", dest="download", action="store_false")
    p.set_defaults(download=True)
    p.add_argument("--normalization", choices=["none", "standard"], default="standard")
    p.add_argument("--augmentation", choices=["none", "standard"], default="none")
    p.add_argument("--model", default="lenet5", choices=available_models())
    p.add_argument("--trials", type=int, default=1)
    p.add_argument(
        "--allow-shared-realization",
        action="store_true",
        help=(
            "Legacy/diagnostic mode only: allow several optimization trials to "
            "reuse one weak-label realization. Main reported experiments should "
            "prepare one independent weak realization per trial."
        ),
    )
    p.add_argument("--seed", type=int, default=0, help="Base seed; trial r uses seed+r-1.")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--val-batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.999)
    p.add_argument("--adam-eps", type=float, default=1e-8)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--overwrite", action="store_true")
    return p


def validate_args(p: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    if a.trials <= 0: p.error("--trials must be > 0.")
    if a.seed < 0: p.error("--seed must be >= 0.")
    if a.epochs <= 0: p.error("--epochs must be > 0.")
    if a.batch_size <= 0: p.error("--batch-size must be > 0.")
    if a.val_batch_size is not None and a.val_batch_size <= 0: p.error("--val-batch-size must be > 0.")
    if a.lr <= 0: p.error("--lr must be > 0.")
    if a.weight_decay < 0: p.error("--weight-decay must be >= 0.")
    if not 0.0 <= a.beta1 < 1.0: p.error("--beta1 must lie in [0,1).")
    if not 0.0 <= a.beta2 < 1.0: p.error("--beta2 must lie in [0,1).")
    if a.adam_eps <= 0: p.error("--adam-eps must be > 0.")
    if a.num_workers < 0: p.error("--num-workers must be >= 0.")
    if a.gpu_id < 0: p.error("--gpu-id must be >= 0.")


def set_reproducibility(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)


def seed_worker(worker_id: int) -> None:
    del worker_id
    s = torch.initial_seed() % (2**32)
    np.random.seed(s); random.seed(s)


def resolve_device(name: str, gpu_id: int) -> torch.device:
    if name == "cpu": return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable.")
        if gpu_id >= torch.cuda.device_count(): raise RuntimeError("Requested GPU index is not visible.")
        return torch.device(f"cuda:{gpu_id}")
    if torch.cuda.is_available():
        if gpu_id >= torch.cuda.device_count(): raise RuntimeError("Requested GPU index is not visible.")
        return torch.device(f"cuda:{gpu_id}")
    return torch.device("cpu")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def source_control_metadata() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    def run_git(*args: str):
        try:
            return subprocess.run(["git", *args], cwd=root, check=False, capture_output=True, text=True, timeout=5)
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            return None
    head = run_git("rev-parse", "HEAD")
    branch = run_git("rev-parse", "--abbrev-ref", "HEAD")
    dirty = run_git("diff", "--quiet", "HEAD", "--")
    ok = head is not None and head.returncode == 0
    return {
        "git_available": ok,
        "git_commit": head.stdout.strip() if ok else None,
        "git_branch": branch.stdout.strip() if branch is not None and branch.returncode == 0 else None,
        "git_dirty_tracked": dirty.returncode != 0 if ok and dirty is not None else None,
    }


def backend_metadata() -> dict[str, Any]:
    cudnn = torch.backends.cudnn.is_available()
    cuda_backend = getattr(torch.backends, "cuda", None)
    matmul = getattr(cuda_backend, "matmul", None)
    return {
        "policy": REPRODUCIBILITY_POLICY,
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark) if cudnn else None,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic) if cudnn else None,
        "torch_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32) if cudnn and hasattr(torch.backends.cudnn, "allow_tf32") else None,
        "cuda_matmul_allow_tf32": bool(matmul.allow_tf32) if matmul is not None and hasattr(matmul, "allow_tf32") else None,
    }


def environment_metadata(device: torch.device) -> dict[str, Any]:
    return {
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
        "torch": torch.__version__, "torchvision": torchvision.__version__, "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device.index or 0) if device.type == "cuda" else None,
        "cuda_available": bool(torch.cuda.is_available()), "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "backend_reproducibility": backend_metadata(),
    }


def prepare_output_dir(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite: raise FileExistsError(f"Output directory is not empty: {path}.")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def verify_prepared_file(meta: dict[str, Any], filename: str, array: np.ndarray) -> None:
    files = meta.get("files")
    if not isinstance(files, dict) or filename not in files:
        raise RuntimeError(f"Prepared metadata is missing the hash for {filename}.")
    expected = files[filename].get("sha256")
    actual = sha256_array(array)
    if expected != actual:
        raise RuntimeError(
            f"Prepared artifact hash mismatch for {filename}: expected {expected}, got {actual}."
        )


def weak_realization_records(meta: dict[str, Any]) -> list[dict[str, Any]]:
    records = meta.get("weak_realizations")
    if isinstance(records, list) and records:
        return [dict(r) for r in records]
    return [{
        "realization_index": 1,
        "weak_seed": int(meta.get("weak_seed", -1)),
        "weak_train_file": "weak_train.npy",
        "weak_val_file": "weak_val.npy",
    }]


def load_prepared(prepared_dir: Path, *, trials: int, allow_shared: bool):
    meta = load_json(prepared_dir / "metadata.json")
    if meta.get("official_test_loaded") is not False:
        raise RuntimeError("Prepared realization does not record official-test isolation.")
    tr_idx = np.load(prepared_dir / "train_indices.npy", allow_pickle=False).astype(np.int64, copy=False)
    va_idx = np.load(prepared_dir / "val_indices.npy", allow_pickle=False).astype(np.int64, copy=False)
    verify_prepared_file(meta, "train_indices.npy", tr_idx)
    verify_prepared_file(meta, "val_indices.npy", va_idx)
    if np.intersect1d(tr_idx, va_idx).size:
        raise ValueError("Prepared train and validation indices overlap.")

    records = weak_realization_records(meta)
    shared = False
    if len(records) < trials:
        if allow_shared and len(records) == 1:
            records = [dict(records[0]) for _ in range(trials)]
            shared = True
        else:
            raise RuntimeError(
                f"Prepared data contains {len(records)} weak realization(s) but "
                f"{trials} trials were requested. Main experiments require one "
                "independent weak-label realization per trial. Re-run prepare.py "
                f"with --realizations {trials}, or use --allow-shared-realization "
                "only for legacy/diagnostic replication."
            )
    records = records[:trials]
    k = int(meta["num_classes"])
    loaded = []
    for trial_index, record in enumerate(records, start=1):
        train_file = str(record["weak_train_file"])
        val_file = str(record["weak_val_file"])
        weak_tr = np.load(prepared_dir / train_file, allow_pickle=False).astype(np.uint8, copy=False)
        weak_va = np.load(prepared_dir / val_file, allow_pickle=False).astype(np.uint8, copy=False)
        if weak_tr.shape != (tr_idx.size, k):
            raise ValueError(f"{train_file} does not align with train_indices.npy.")
        if weak_va.shape != (va_idx.size, k):
            raise ValueError(f"{val_file} does not align with val_indices.npy.")
        verify_prepared_file(meta, train_file, weak_tr)
        verify_prepared_file(meta, val_file, weak_va)
        loaded.append({
            "trial_index": trial_index,
            "realization_index": int(record.get("realization_index", 1)),
            "weak_seed": int(record.get("weak_seed", -1)),
            "weak_train_file": train_file,
            "weak_val_file": val_file,
            "weak_train_sha256": sha256_array(weak_tr),
            "weak_val_sha256": sha256_array(weak_va),
            "weak_train": weak_tr,
            "weak_val": weak_va,
            "shared_across_trials": shared,
        })
    if not shared:
        seeds = [r["weak_seed"] for r in loaded]
        if len(set(seeds)) != len(seeds):
            raise RuntimeError("Main repeated trials require distinct weak-label seeds.")
    return meta, tr_idx, va_idx, loaded


def build_loaders(*, dataset_name, data_root, download, normalization, augmentation, train_indices,
                  val_indices, weak_train, weak_val, batch_size, val_batch_size, num_workers,
                  loader_seed, pin_memory):
    train_base = load_dataset(dataset_name, root=data_root, split="train", view="train", download=download,
                              normalization=normalization, augmentation=augmentation)
    val_base = load_dataset(dataset_name, root=data_root, split="train", view="eval", download=download,
                            normalization=normalization, augmentation="none")
    train_ds = WeakLabelDataset(train_base, train_indices, weak_train)
    val_ds = WeakLabelDataset(val_base, val_indices, weak_val)
    train_g = torch.Generator().manual_seed(loader_seed)
    val_g = torch.Generator().manual_seed(loader_seed)
    common = dict(drop_last=False, num_workers=num_workers, pin_memory=pin_memory,
                  worker_init_fn=seed_worker, persistent_workers=False)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=train_g, **common),
        DataLoader(val_ds, batch_size=val_batch_size, shuffle=False, generator=val_g, **common),
    )


def run_epoch(*, model, loader, criterion, device, optimizer) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    loss_sum = 0.0; count = 0
    ctx = torch.enable_grad() if is_train else torch.inference_mode()
    with ctx:
        for images, weak_targets in loader:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            weak_targets = weak_targets.to(device, non_blocking=(device.type == "cuda"))
            if is_train: optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, weak_targets)
            if not torch.isfinite(loss): raise FloatingPointError("Non-finite Stage-1 BCE.")
            if is_train:
                loss.backward(); optimizer.step()
            n = int(logits.numel()); loss_sum += float(loss.detach().item()) * n; count += n
    if count == 0: raise RuntimeError("DataLoader produced no weak-label coordinates.")
    return loss_sum / count


def write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["epoch", "train_bce", "val_bce", "lr", "train_seconds", "val_seconds",
              "epoch_seconds", "cumulative_seconds", "is_best"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def sample_std(values: list[float]) -> float:
    return 0.0 if len(values) <= 1 else float(np.std(np.asarray(values, dtype=np.float64), ddof=1))


def window_stats(history: list[dict[str, Any]], key: str, window: int = 10) -> dict[str, Any]:
    rows = history[-min(window, len(history)):]
    vals = [float(r[key]) for r in rows]
    return {"requested_window": window, "realized_window": len(vals), "mean": float(np.mean(vals)), "std": sample_std(vals)}


def write_epoch_aggregate(path: Path, histories: list[list[dict[str, Any]]]) -> None:
    if not histories: raise ValueError("No Stage-1 histories to aggregate.")
    n_epochs = len(histories[0])
    if any(len(h) != n_epochs for h in histories): raise ValueError("Stage-1 trial histories have unequal lengths.")
    fields = ["epoch", "trials", "train_bce_mean", "train_bce_std", "val_bce_mean", "val_bce_std",
              "train_seconds_mean", "train_seconds_std", "val_seconds_mean", "val_seconds_std",
              "epoch_seconds_mean", "epoch_seconds_std"]
    rows = []
    for e in range(n_epochs):
        erows = [h[e] for h in histories]
        def vals(k): return [float(r[k]) for r in erows]
        tb, vb, ts, vs, es = vals("train_bce"), vals("val_bce"), vals("train_seconds"), vals("val_seconds"), vals("epoch_seconds")
        rows.append({"epoch": e+1, "trials": len(histories), "train_bce_mean": float(np.mean(tb)), "train_bce_std": sample_std(tb),
                     "val_bce_mean": float(np.mean(vb)), "val_bce_std": sample_std(vb), "train_seconds_mean": float(np.mean(ts)),
                     "train_seconds_std": sample_std(ts), "val_seconds_mean": float(np.mean(vs)), "val_seconds_std": sample_std(vs),
                     "epoch_seconds_mean": float(np.mean(es)), "epoch_seconds_std": sample_std(es)})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def train_one_trial(*, trial_index, trial_seed, trial_dir, experiment_config, dataset_name, num_classes,
                    model_name, train_indices, val_indices, weak_realization, data_root, download,
                    normalization, augmentation, batch_size, val_batch_size, num_workers, device, lr,
                    weight_decay, beta1, beta2, adam_eps, epochs):
    trial_dir.mkdir(parents=True, exist_ok=False)
    set_reproducibility(trial_seed)
    if device.type == "cuda":
        torch.cuda.set_device(device); torch.cuda.reset_peak_memory_stats(device)
    train_loader, val_loader = build_loaders(dataset_name=dataset_name, data_root=data_root, download=download,
        normalization=normalization, augmentation=augmentation, train_indices=train_indices, val_indices=val_indices,
        weak_train=weak_realization["weak_train"], weak_val=weak_realization["weak_val"], batch_size=batch_size, val_batch_size=val_batch_size,
        num_workers=num_workers, loader_seed=trial_seed, pin_memory=(device.type == "cuda"))
    model = build_model(model_name, num_classes=num_classes).to(device)
    criterion = Stage1BCELoss(reduction="mean")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(beta1, beta2), eps=adam_eps, weight_decay=weight_decay)
    trial_config = dict(experiment_config)
    trial_config.update({
        "trial_index": int(trial_index), "trial_seed": int(trial_seed), "seed": int(trial_seed),
        "weak_realization_index": int(weak_realization["realization_index"]),
        "weak_seed": int(weak_realization["weak_seed"]),
        "weak_train_file": weak_realization["weak_train_file"],
        "weak_val_file": weak_realization["weak_val_file"],
        "weak_train_sha256": weak_realization["weak_train_sha256"],
        "weak_val_sha256": weak_realization["weak_val_sha256"],
        "weak_realization_shared_across_trials": bool(weak_realization["shared_across_trials"]),
        "trial_output_dir": str(trial_dir.resolve()), "trainable_parameters": count_trainable_parameters(model),
        "backend_reproducibility": backend_metadata(),
    })
    save_json(trial_dir / "run_config.json", trial_config)
    save_json(trial_dir / "environment.json", environment_metadata(device))
    best_val = float("inf"); best_epoch = -1; history = []
    best_path = trial_dir / "best_stage1.pt"; last_path = trial_dir / "last_stage1.pt"
    trial_start = time.perf_counter(); cumulative = 0.0
    print(f"[Stage-1][trial {trial_index:02d}] seed={trial_seed} | model={model_name}")
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        t0 = time.perf_counter(); train_bce = run_epoch(model=model, loader=train_loader, criterion=criterion, device=device, optimizer=optimizer); train_sec = time.perf_counter()-t0
        t0 = time.perf_counter(); val_bce = run_epoch(model=model, loader=val_loader, criterion=criterion, device=device, optimizer=None); val_sec = time.perf_counter()-t0
        epoch_sec = time.perf_counter()-epoch_start; cumulative += epoch_sec
        is_best = val_bce < best_val
        if is_best: best_val = float(val_bce); best_epoch = int(epoch)
        ckpt = {"stage": "stage1", "trial_index": int(trial_index), "trial_seed": int(trial_seed), "epoch": int(epoch),
                "best_epoch": int(best_epoch), "best_val_bce": float(best_val), "current_val_bce": float(val_bce),
                "dataset": dataset_name, "num_classes": int(num_classes), "model_name": model_name,
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "run_config": trial_config}
        if is_best: torch.save(ckpt, best_path)
        torch.save(ckpt, last_path)
        row = {"epoch": int(epoch), "train_bce": float(train_bce), "val_bce": float(val_bce),
               "lr": float(optimizer.param_groups[0]["lr"]), "train_seconds": float(train_sec), "val_seconds": float(val_sec),
               "epoch_seconds": float(epoch_sec), "cumulative_seconds": float(cumulative), "is_best": bool(is_best)}
        history.append(row); write_history(trial_dir / "history.csv", history)
        marker = " *" if is_best else ""
        print(f"[trial {trial_index:02d}] epoch={epoch:03d}/{epochs:03d} | train_bce={train_bce:.6f} | val_bce={val_bce:.6f} | time={epoch_sec:.2f}s{marker}")
    total = time.perf_counter()-trial_start
    peak = float(torch.cuda.max_memory_allocated(device)/(1024.0**2)) if device.type == "cuda" else None
    summary = {"trial_index": int(trial_index), "trial_seed": int(trial_seed), "best_epoch": int(best_epoch),
               "best_val_bce": float(best_val), "total_seconds": float(total),
               "train_phase_seconds": float(sum(r["train_seconds"] for r in history)),
               "validation_phase_seconds": float(sum(r["val_seconds"] for r in history)),
               "peak_cuda_memory_mb": peak, "best_checkpoint": str(best_path), "last_checkpoint": str(last_path),
               "last_10_train_bce": window_stats(history, "train_bce"), "last_10_val_bce": window_stats(history, "val_bce"),
               "selection_used_test": False, "selection_used_Q_true": False, "anchors_used": False, "official_test_used": False}
    save_json(trial_dir / "summary.json", summary)
    del optimizer, criterion, model, train_loader, val_loader
    if device.type == "cuda": torch.cuda.empty_cache()
    return summary, history


def main() -> None:
    p = build_parser(); a = p.parse_args(); validate_args(p, a)
    source_control = source_control_metadata()
    prepared_dir = Path(a.prepared_dir)
    meta, tr_idx, va_idx, weak_realizations = load_prepared(
        prepared_dir, trials=a.trials, allow_shared=a.allow_shared_realization
    )
    dataset_name = str(meta["dataset"]); k = int(meta["num_classes"])
    dataset_spec = get_dataset_spec(dataset_name)
    model_spec = get_model_spec(a.model)
    if dataset_spec.modality == "image":
        compatible = (
            model_spec.input_kind == "image"
            and model_spec.input_channels == dataset_spec.input_channels
        )
    elif dataset_spec.modality == "vector":
        compatible = (
            model_spec.input_kind == "vector"
            and model_spec.input_dim == dataset_spec.feature_dim
        )
    else:
        raise ValueError(f"Unsupported dataset modality {dataset_spec.modality!r}.")
    if not compatible:
        raise ValueError(
            f"Model {a.model} is incompatible with dataset {dataset_name}: "
            f"dataset modality={dataset_spec.modality}, "
            f"feature_dim={dataset_spec.feature_dim}, "
            f"input_channels={dataset_spec.input_channels}."
        )
    out = Path(a.output_dir); prepare_output_dir(out, a.overwrite)
    set_reproducibility(a.seed); device = resolve_device(a.device, a.gpu_id)
    if device.type == "cuda": torch.cuda.set_device(device)
    seeds = [int(a.seed+i) for i in range(a.trials)]; val_bs = a.val_batch_size or a.batch_size
    shared_realization = bool(
        a.allow_shared_realization
        and len(set(r["weak_seed"] for r in weak_realizations)) == 1
    )
    trial_protocol = (
        "legacy_fixed_weak_realization_vary_optimization_seed"
        if shared_realization
        else TRIAL_PROTOCOL
    )
    experiment_config = {
        "stage": "stage1", "trial_protocol": trial_protocol, "trials": int(a.trials), "base_stage1_seed": int(a.seed),
        "trial_seeds": seeds,
        "prepared_realization_fixed_across_trials": shared_realization,
        "weak_realization_varies_across_trials": not shared_realization,
        "weak_realization_seeds": [int(r["weak_seed"]) for r in weak_realizations],
        "what_varies_across_trials": (
            "Stage-1 model initialization, DataLoader shuffle, and enabled train-view augmentation; one weak-label realization is shared"
            if shared_realization
            else "Weak-label realization, Stage-1 model initialization, DataLoader shuffle, and enabled train-view augmentation; balance/split/anchors/Q stay fixed"
        ),
        "prepared_dir": str(prepared_dir.resolve()), "prepared_dir_argument": a.prepared_dir,
        "prepared_file_hashes": meta.get("files"), "prepared_balance_seed": meta.get("balance_seed"),
        "prepared_split_seed": meta.get("split_seed"), "prepared_weak_seed": meta.get("weak_seed"),
        "prepared_weak_realization_count": int(meta.get("weak_realization_count", 1)),
        "dataset": dataset_name, "prepared_setting_for_bookkeeping": meta.get("setting"), "num_classes": k,
        "model": a.model, "optimizer": "torch.optim.AdamW", "scheduler": None, "epochs": int(a.epochs),
        "batch_size": int(a.batch_size), "val_batch_size": int(val_bs), "lr": float(a.lr), "weight_decay": float(a.weight_decay),
        "betas": [float(a.beta1), float(a.beta2)], "adam_eps": float(a.adam_eps), "num_workers": int(a.num_workers),
        "normalization": a.normalization, "augmentation": a.augmentation,
        "preprocessing": preprocessing_metadata(dataset_name, normalization=a.normalization, augmentation=a.augmentation),
        "reproducibility_policy": REPRODUCIBILITY_POLICY, "backend_reproducibility": backend_metadata(), "source_control": source_control,
        "checkpoint_selection": "minimum weak validation BCE within each trial only", "official_test_used": False,
        "Q_true_loaded": False, "Q_true_used": False, "Q_hat_loaded": False, "Q_hat_used": False,
        "anchor_indices_loaded": False, "anchors_used": False, "true_train_val_labels_used": False,
    }
    save_json(out / "experiment_config.json", experiment_config); save_json(out / "environment.json", environment_metadata(device))
    print(f"[Stage-1] dataset={dataset_name} | setting={meta.get('setting')} | model={a.model}")
    print(f"[Stage-1] trials={a.trials} | optimization seeds={seeds}")
    print(f"[Stage-1] weak seeds={[r['weak_seed'] for r in weak_realizations]} | independent realizations={experiment_config['weak_realization_varies_across_trials']}")
    print(f"[Stage-1] device={device} | reproducibility={REPRODUCIBILITY_POLICY}")
    print("[Stage-1] official test/Q_true/Q_hat/anchors/true labels: NOT loaded")
    summaries=[]; histories=[]; exp_start=time.perf_counter()
    for idx, (seed, weak_realization) in enumerate(zip(seeds, weak_realizations), start=1):
        trial_dir = out / f"trial_{idx:02d}_seed_{seed}"
        s,h = train_one_trial(trial_index=idx, trial_seed=seed, trial_dir=trial_dir, experiment_config=experiment_config,
            dataset_name=dataset_name, num_classes=k, model_name=a.model, train_indices=tr_idx, val_indices=va_idx,
            weak_realization=weak_realization, data_root=a.data_root, download=a.download, normalization=a.normalization,
            augmentation=a.augmentation, batch_size=a.batch_size, val_batch_size=val_bs, num_workers=a.num_workers,
            device=device, lr=a.lr, weight_decay=a.weight_decay, beta1=a.beta1, beta2=a.beta2, adam_eps=a.adam_eps, epochs=a.epochs)
        summaries.append(s); histories.append(h)
    exp_sec = time.perf_counter()-exp_start; write_epoch_aggregate(out / "epoch_summary.csv", histories)
    best=[float(s["best_val_bce"]) for s in summaries]; totals=[float(s["total_seconds"]) for s in summaries]; trains=[float(s["train_phase_seconds"]) for s in summaries]
    exp_summary = {"trials": int(a.trials), "trial_seeds": seeds,
        "weak_realization_seeds": [int(r["weak_seed"]) for r in weak_realizations],
        "weak_realization_varies_across_trials": bool(experiment_config["weak_realization_varies_across_trials"]),
        "trial_directories": [f"trial_{i:02d}_seed_{s}" for i,s in enumerate(seeds,start=1)],
        "best_epochs": [int(s["best_epoch"]) for s in summaries], "best_val_bce_values": best,
        "best_val_bce_mean": float(np.mean(best)), "best_val_bce_std": sample_std(best),
        "trial_total_seconds_values": totals, "trial_total_seconds_mean": float(np.mean(totals)), "trial_total_seconds_std": sample_std(totals),
        "trial_train_seconds_values": trains, "trial_train_seconds_mean": float(np.mean(trains)), "trial_train_seconds_std": sample_std(trains),
        "experiment_total_seconds": float(exp_sec), "std_convention": "sample standard deviation (ddof=1) when trials>1; 0.0 when trials=1",
        "official_test_used": False, "Q_hat_available": False,
        "next_step": "Run src.stage1.estimate_q once on this experiment directory to estimate one Q_hat per trial."}
    save_json(out / "experiment_summary.json", exp_summary)
    print("Stage-1 repeated-trial training complete.")
    print(f"best_val_bce={exp_summary['best_val_bce_mean']:.6f} ± {exp_summary['best_val_bce_std']:.6f}")
    print("Next: run src.stage1.estimate_q on this experiment directory.")


if __name__ == "__main__":
    main()
