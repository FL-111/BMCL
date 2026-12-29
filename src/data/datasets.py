from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    torchvision_name: Optional[str]
    num_classes: int
    input_channels: Optional[int]
    image_size: Optional[Tuple[int, int]]
    modality: str = "image"
    feature_dim: Optional[int] = None


DATASET_SPECS: Dict[str, DatasetSpec] = {
    "mnist": DatasetSpec("MNIST", "MNIST", 10, 1, (28, 28)),
}
_ALIASES = {"mnist": "mnist"}
_NORMALIZATION_STATS = {}


def canonical_dataset_name(dataset_name: str) -> str:
    key = dataset_name.strip().lower()
    if key not in _ALIASES:
        raise ValueError(
            f"Unsupported dataset_name={dataset_name!r}. "
            f"Available datasets: {available_datasets()}."
        )
    return _ALIASES[key]


def available_datasets() -> Tuple[str, ...]:
    return tuple(DATASET_SPECS.keys())


def get_dataset_spec(dataset_name: str) -> DatasetSpec:
    return DATASET_SPECS[canonical_dataset_name(dataset_name)]


def build_transform(
    dataset_name: str,
    *,
    train: bool,
    normalization: str = "standard",
    augmentation: str = "none",
) -> Callable:


    key = canonical_dataset_name(dataset_name)
    spec = get_dataset_spec(key)

    if spec.modality != "image":
        raise ValueError(
            f"build_transform is image-only; dataset {key!r} has "
            f"modality={spec.modality!r}."
        )

    if normalization not in {"none", "standard"}:
        raise ValueError(
            "normalization must be 'none' or 'standard', "
            f"got {normalization!r}."
        )

    if augmentation not in {"none", "standard"}:
        raise ValueError(
            "augmentation must be 'none' or 'standard', "
            f"got {augmentation!r}."
        )

    ops = []

    ops.append(transforms.ToTensor())

    if normalization == "standard" and key in _NORMALIZATION_STATS:
        mean, std = _NORMALIZATION_STATS[key]
        ops.append(transforms.Normalize(mean=mean, std=std))

    return transforms.Compose(ops)


def preprocessing_metadata(
    dataset_name: str,
    *,
    normalization: str,
    augmentation: str,
) -> dict:
    key = canonical_dataset_name(dataset_name)
    spec = get_dataset_spec(key)
    mean = None
    std = None

    if normalization == "standard" and key in _NORMALIZATION_STATS:
        mean, std = _NORMALIZATION_STATS[key]

    metadata = {
        "dataset": key,
        "modality": spec.modality,
        "feature_dim": spec.feature_dim,
        "normalization": normalization,
        "augmentation": augmentation,
        "train_random_augmentation": False,
        "mean": list(mean) if mean is not None else None,
        "std": list(std) if std is not None else None,
        "validation_anchor_test_are_deterministic": True,
    }

    if spec.modality == "vector":
        metadata["train_random_augmentation"] = False
        metadata["standardization"] = (
            "per-feature z-score using official training split only"
            if normalization == "standard"
            else "none"
        )

    return metadata


def load_dataset(
    dataset_name: str,
    *,
    root: str | Path,
    split: str,
    view: Optional[str] = None,
    transform: Optional[Callable] = None,
    target_transform: Optional[Callable] = None,
    download: bool = True,
    normalization: str = "standard",
    augmentation: str = "none",
) -> Dataset:


    key = canonical_dataset_name(dataset_name)
    split = split.strip().lower()

    if split not in {"train", "test"}:
        raise ValueError(
            f"split must be 'train' or 'test', got {split!r}."
        )

    if view is None:
        view = "train" if split == "train" else "eval"

    view = view.strip().lower()
    if view not in {"train", "eval"}:
        raise ValueError(
            f"view must be 'train' or 'eval', got {view!r}."
        )

    if split == "test" and view != "eval":
        raise ValueError(
            "The official test split must use view='eval'. "
            "Random train-time augmentation is not allowed on test data."
        )

    root = str(Path(root))

    if transform is None:
        transform = build_transform(
            key,
            train=(view == "train"),
            normalization=normalization,
            augmentation=(augmentation if view == "train" else "none"),
        )

    if key == "mnist":
        return datasets.MNIST(
            root=root,
            train=(split == "train"),
            transform=transform,
            target_transform=target_transform,
            download=download,
        )

    raise RuntimeError(f"Unhandled dataset key: {key}")


def load_train_test(
    dataset_name: str,
    *,
    root: str | Path,
    train_transform: Optional[Callable] = None,
    test_transform: Optional[Callable] = None,
    download: bool = True,
    normalization: str = "standard",
    augmentation: str = "none",
) -> Tuple[Dataset, Dataset]:


    train_dataset = load_dataset(
        dataset_name,
        root=root,
        split="train",
        view="train",
        transform=train_transform,
        download=download,
        normalization=normalization,
        augmentation=augmentation,
    )

    test_dataset = load_dataset(
        dataset_name,
        root=root,
        split="test",
        view="eval",
        transform=test_transform,
        download=download,
        normalization=normalization,
        augmentation="none",
    )

    return train_dataset, test_dataset


def _to_numpy_indices(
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


class WeakLabelDataset(Dataset):


    def __init__(
        self,
        base_dataset: Dataset,
        sample_indices: Sequence[int] | np.ndarray | torch.Tensor,
        weak_labels: np.ndarray | torch.Tensor,
    ) -> None:
        self.base_dataset = base_dataset
        self.sample_indices = _to_numpy_indices(
            sample_indices,
            name="sample_indices",
        )

        if isinstance(weak_labels, torch.Tensor):
            weak_labels = weak_labels.detach().cpu().numpy()

        weak = np.asarray(weak_labels)
        if weak.ndim != 2:
            raise ValueError(
                f"weak_labels must have shape [N,K], got {weak.shape}."
            )

        if weak.shape[0] != self.sample_indices.size:
            raise ValueError(
                "sample_indices and weak_labels have different lengths: "
                f"{self.sample_indices.size} != {weak.shape[0]}."
            )

        if np.any(self.sample_indices < 0) or np.any(
            self.sample_indices >= len(base_dataset)
        ):
            raise IndexError("sample_indices contains an out-of-range index.")

        if np.unique(self.sample_indices).size != self.sample_indices.size:
            raise ValueError("sample_indices contains duplicate indices.")

        if np.any((weak != 0) & (weak != 1)):
            raise ValueError("weak_labels must contain only binary 0/1 values.")

        self.weak_labels = np.ascontiguousarray(weak, dtype=np.uint8)

    def __len__(self) -> int:
        return int(self.sample_indices.size)

    def __getitem__(self, item: int):
        original_index = int(self.sample_indices[item])
        image, _ordinary_label = self.base_dataset[original_index]

        weak_target = torch.as_tensor(
            self.weak_labels[item],
            dtype=torch.float32,
        )
        return image, weak_target


def get_targets(dataset: Dataset) -> np.ndarray:

    if hasattr(dataset, "targets"):
        values = getattr(dataset, "targets")
    elif hasattr(dataset, "labels"):
        values = getattr(dataset, "labels")
    else:
        raise AttributeError(
            "Dataset exposes neither `.targets` nor `.labels`."
        )

    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()

    array = np.asarray(values, dtype=np.int64)
    if array.ndim != 1:
        array = array.reshape(-1)

    if len(array) != len(dataset):
        raise ValueError(
            "Extracted target count does not match dataset length: "
            f"{len(array)} != {len(dataset)}."
        )

    return np.ascontiguousarray(array, dtype=np.int64)


def class_counts(
    dataset: Dataset,
    *,
    expected_num_classes: Optional[int] = None,
) -> Dict[int, int]:
    targets = get_targets(dataset)
    classes, counts = np.unique(targets, return_counts=True)

    result = {
        int(cls): int(count)
        for cls, count in zip(classes.tolist(), counts.tolist())
    }

    if expected_num_classes is not None:
        expected_classes = set(range(expected_num_classes))
        observed_classes = set(result.keys())

        if observed_classes != expected_classes:
            raise ValueError(
                "Observed class IDs do not match expected classes. "
                f"Expected {sorted(expected_classes)}, "
                f"observed {sorted(observed_classes)}."
            )

    return result


def validate_dataset_against_spec(
    dataset: Dataset,
    dataset_name: str,
) -> None:
    spec = get_dataset_spec(dataset_name)
    counts = class_counts(
        dataset,
        expected_num_classes=spec.num_classes,
    )

    if any(count <= 0 for count in counts.values()):
        raise ValueError(f"{spec.name} contains an empty class.")
