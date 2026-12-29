from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LeNet5(nn.Module):


    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=0)
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(
                f"LeNet5 expects [B,1,H,W], got {tuple(x.shape)}."
            )

        if x.shape[-2:] == (28, 28):
            x = F.pad(x, (2, 2, 2, 2))
        elif x.shape[-2:] != (32, 32):
            raise ValueError(
                "LeNet5 expects 28x28 or 32x32 grayscale inputs, "
                f"got {tuple(x.shape[-2:])}."
            )

        x = torch.tanh(self.conv1(x))
        x = self.pool1(x)

        x = torch.tanh(self.conv2(x))
        x = self.pool2(x)

        x = torch.flatten(x, 1)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))


        return self.fc3(x)


class MLP300x3(nn.Module):


    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 300)
        self.bn1 = nn.BatchNorm1d(300)

        self.fc2 = nn.Linear(300, 300)
        self.bn2 = nn.BatchNorm1d(300)

        self.fc3 = nn.Linear(300, 300)
        self.bn3 = nn.BatchNorm1d(300)

        self.fc4 = nn.Linear(300, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(
                f"MLP300x3 expects [B,1,28,28], got {tuple(x.shape)}."
            )
        if x.shape[-2:] != (28, 28):
            raise ValueError(
                "MLP300x3 expects 28x28 grayscale inputs, "
                f"got {tuple(x.shape[-2:])}."
            )

        x = torch.flatten(x, 1)

        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=True)

        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x, inplace=True)

        x = self.fc3(x)
        x = self.bn3(x)
        x = F.relu(x, inplace=True)


        return self.fc4(x)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    paper: str
    input_channels: Optional[int]
    architecture_family: str
    input_kind: str = "image"
    input_dim: Optional[int] = None


MODEL_SPECS: Dict[str, ModelSpec] = {
    "lenet5": ModelSpec(
        name="LeNet-5",
        paper="LeCun et al., Proceedings of the IEEE, 1998",
        input_channels=1,
        architecture_family="LeNet-5",
    ),
    "mlp300x3": ModelSpec(
        name="MLP-3x300",
        paper="Wang et al., ICML 2024 (SCARCE)",
        input_channels=1,
        architecture_family="MLP",
    ),
}


_MODEL_BUILDERS: Dict[str, Callable[[int], nn.Module]] = {
    "lenet5": lambda num_classes: LeNet5(num_classes),
    "mlp300x3": lambda num_classes: MLP300x3(num_classes),
}


def available_models() -> Tuple[str, ...]:
    return tuple(sorted(_MODEL_BUILDERS.keys()))


def get_model_spec(model_name: str) -> ModelSpec:
    key = model_name.lower()
    if key not in MODEL_SPECS:
        raise ValueError(
            f"Unknown model {model_name!r}; available={available_models()}."
        )
    return MODEL_SPECS[key]


def build_model(model_name: str, num_classes: int) -> nn.Module:


    key = model_name.lower()

    if key not in _MODEL_BUILDERS:
        raise ValueError(
            f"Unknown model {model_name!r}; available={available_models()}."
        )
    if num_classes <= 1:
        raise ValueError(f"num_classes must be >1, got {num_classes}.")

    return _MODEL_BUILDERS[key](num_classes)


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
