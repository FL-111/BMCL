# BMCL

**Learning from Multiple Biased Complementary Labels: Posterior Identifiability and Set Likelihood**

This repository provides a MNIST example of BMCL, including auxiliary-model training, anchor-based exclusion-matrix estimation, set-likelihood training, and evaluation.

## Requirements

Python 3.10 or later is recommended. Install compatible versions of PyTorch and torchvision for your device.

```bash
python -m pip install "numpy>=1.24,<3" "torch>=2.6,<3" "torchvision>=0.21,<1" "Pillow>=9"
```

## Run

From the repository root:

```bash
python demo.py
```

The program downloads MNIST if necessary and runs a complete experiment under the B2 setting with structural zeros. For B2 without structural zeros:

```bash
python demo.py --setting biased_2_without0 --work-dir output_without0
```

Optional arguments include `--device cpu` or `--device cuda`, `--data-root`, `--no-download`, `--work-dir`, and `--dry-run`.

## Configuration

| Parameter | Stage 1 | Stage 2 |
| --- | --- | --- |
| Model | LeNet-5 | MLP (300 × 3) |
| Epochs | 30 | 150 |
| Batch size | 128 | 128 |
| Optimizer | AdamW | AdamW |
| Learning rate | 0.001 | 0.001 |
| Weight decay | 0.0001 | 0.0001 |

The balanced sample pool uses a 10% validation split and 10 clean anchors per class, with no random data augmentation. The matrix-estimation clipping parameter is 1e-6 and the uniform-mixing parameter is 0.001. The official test set is used for evaluation.

## Code structure

- `src/data/`: data loading, splitting, and complementary-label generation.
- `src/models/`: network architectures.
- `src/stage1/`: auxiliary training and exclusion-matrix estimation.
- `src/stage2/`: set-likelihood training and evaluation.
- `tests/`: numerical tests of the core algorithms.
- `demo.py`: end-to-end example.

The default output directory is `output/`. Test accuracy is recorded in `output/stage2/test_summary.json`.

## Tests

```bash
python -m unittest discover -s tests -v
```

This example demonstrates the BMCL workflow on MNIST.
