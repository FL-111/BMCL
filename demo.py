from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = "0"
BATCH_SIZE = "128"
STAGE1_EPOCHS = "30"
STAGE2_EPOCHS = "150"
LR = "0.001"
WEIGHT_DECAY = "0.0001"
GAMMA = "0.001"
EPSILON = "0.000001"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--setting", choices=["biased_2_without0", "biased_2_with0"],
                   default="biased_2_with0")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--work-dir", type=Path, default=ROOT / "output")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Print commands without training.")
    args = p.parse_args()

    out = args.work_dir.resolve()
    data = args.data_root.resolve()
    prepared, stage1, stage2 = (out / s for s in ("prepared", "stage1", "stage2"))
    download = ["--no-download"] if args.no_download else []
    common = ["--data-root", str(data), "--device", args.device, "--batch-size", BATCH_SIZE, *download]
    optim = ["--lr", LR, "--weight-decay", WEIGHT_DECAY, "--val-batch-size", BATCH_SIZE,
             "--normalization", "standard", "--augmentation", "none",
             "--beta1", "0.9", "--beta2", "0.999", "--adam-eps", "1e-8"]
    commands = [
        ("src.data.prepare", [
            "--dataset", "mnist", "--setting", args.setting,
            "--data-root", str(data), "--output-dir", str(prepared),
            "--balance-seed", SEED, "--split-seed", SEED, "--weak-seed", SEED,
            "--b2-q-structure-seed", SEED, "--realizations", "1",
            "--anchor-per-class", "10", "--val-ratio", "0.1", *download,
        ]),
        ("src.stage1.train", [
            "--prepared-dir", str(prepared), "--output-dir", str(stage1),
            "--model", "lenet5", "--seed", SEED, "--trials", "1", "--epochs", STAGE1_EPOCHS,
            *optim, *common,
        ]),
        ("src.stage1.estimate_q", [
            "--stage1-run-dir", str(stage1), "--prepared-dir", str(prepared),
            "--anchor-subset-seed", SEED, "--skip-synthetic-diagnostics", *common,
        ]),
        ("src.stage2.train", [
            "--stage1-run-dir", str(stage1), "--prepared-dir", str(prepared),
            "--output-dir", str(stage2), "--model", "mlp300x3", "--trials", "1",
            "--epochs", STAGE2_EPOCHS, "--q-source", "estimated",
            "--gamma", GAMMA, "--q-epsilon", EPSILON, *optim, *common,
        ]),
        ("src.stage2.evaluate", [
            "--stage2-run-dir", str(stage2), *common,
        ]),
    ]
    if not args.dry_run and out.exists() and any(out.iterdir()):
        p.error(f"Output directory is not empty: {out}. Choose a new --work-dir.")
    for module, argv in commands:
        command = [sys.executable, "-m", module, *argv]
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)
    print(f"Test summary: {stage2 / 'test_summary.json'}")


if __name__ == "__main__":
    main()
