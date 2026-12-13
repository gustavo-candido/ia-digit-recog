import sys
from pathlib import Path

import numpy as np
from torchvision.datasets import MNIST

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

def load_data():
    train = MNIST(DATA_DIR, train=True, download=True)
    test = MNIST(DATA_DIR, train=False, download=True)
    return train, test


def get_sample(dataset, index):
    img, label = dataset[index]
    return np.array(img), label


def pixel_color(value, layer):
    return f"\x1b[{layer};2;{value};{value};{value}m"


def render_image(img):
    lines = []
    for row in range(0, img.shape[0], 2):
        top = img[row]
        bottom = img[row + 1]
        cells = [
            pixel_color(t, 38) + pixel_color(b, 48) + "▀"
            for t, b in zip(top, bottom)
        ]
        lines.append("".join(cells) + "\x1b[0m")
    return "\n".join(lines)


def show_sample(dataset, index):
    img, label = get_sample(dataset, index)
    print(render_image(img))
    print(f"index: {index}  label: {label}")


def main():
    train, test = load_data()
    print(f"train: {len(train)}  test: {len(test)}")

    for index in range(0,5):
        show_sample(train, index)


if __name__ == "__main__":
    main()