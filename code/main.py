from pathlib import Path

import torch
from torchvision.datasets import MNIST

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main():
    print(torch.cuda.is_available())

    train = MNIST(DATA_DIR / "train", train=True, download=True)
    test = MNIST(DATA_DIR / "test", train=False, download=True)

    print(f"train: {len(train)}")
    print(f"test: {len(test)}")


if __name__ == "__main__":
    main()
