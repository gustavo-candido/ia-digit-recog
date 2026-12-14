import copy
import numpy as np
import torch
from dataclasses import dataclass
from pathlib import Path
from torch.utils.data import Dataset, TensorDataset
from torchvision.datasets import MNIST

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
NUM_CLASSES = 10
SEED = 673

@dataclass
class ModelDataDTO:
    train_dataset: Dataset
    validation_dataset: Dataset
    test_dataset: Dataset

@dataclass
class DataStatsDTO:
    train_freq: list[int]
    validation_freq: list[int]
    test_freq: list[int]
    mean: float
    std: float

def load_data(root=DATA_DIR):
    train = MNIST(root, train=True, download=True)
    test = MNIST(root, train=False, download=True)
    return train, test

def get_sample(dataset, index) -> tuple[np.ndarray, str]:
    img, label = dataset[index]
    return np.array(img), label

def digit_freq(dataset) -> list[int]:
    return torch.bincount(dataset.targets, minlength=NUM_CLASSES).tolist()

def first_index_of(dataset, digits) -> list[int]:
    return [(dataset.targets == digit).nonzero()[0].item() for digit in digits]

def pixel_mean_std(dataset) -> tuple[float, float]:
    white = 255.0
    pixels = dataset.data.float() / white
    return pixels.mean().item(), pixels.std().item()

def subset(dataset, mask):
    part = copy.copy(dataset)
    part.data = dataset.data[mask]
    part.targets = dataset.targets[mask]
    return part

def stratify(targets, rate) -> torch.Tensor:
    generator = torch.Generator().manual_seed(SEED)
    validation_indices = []
    for digit in range(NUM_CLASSES):
        indices = (targets == digit).nonzero().flatten()
        shuffled = indices[torch.randperm(len(indices), generator=generator)]
        validation_indices.append(shuffled[:round(len(indices) * rate)])
    return torch.cat(validation_indices)

def split_validation_set(train, rate, strategy=stratify):
    is_validation = torch.zeros(len(train.targets), dtype=torch.bool)
    is_validation[strategy(train.targets, rate)] = True
    return subset(train, ~is_validation), subset(train, is_validation)

def normalize(dataset, mean, std) -> TensorDataset:
    white = 255.0
    pixels = dataset.data.float() / white
    images = ((pixels - mean) / std).unsqueeze(1)
    return TensorDataset(images, dataset.targets)
