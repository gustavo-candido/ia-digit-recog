import numpy as np
import torch
from pathlib import Path
from torchvision.datasets import MNIST

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
NUM_CLASSES = 10

def load_data(root=DATA_DIR):
    train = MNIST(root, train=True, download=True)
    test = MNIST(root, train=False, download=True)
    return train, test

def get_sample(dataset, index) -> tuple[np.ndarray, str]:
    img, label = dataset[index]
    return np.array(img), label

def digit_freq(dataset) -> list[int]:
    return torch.bincount(dataset.targets, minlength=NUM_CLASSES).tolist()

def pixel_mean_std(dataset) -> tuple[float, float]:
    white = 255.0
    pixels = dataset.data.float() / white
    return pixels.mean().item(), pixels.std().item()