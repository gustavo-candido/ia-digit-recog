# Description:
# Checks that no image appears twice among the 70 000 MNIST
# images (train + test), comparing the SHA-256 hash of the
# raw pixels of every image.
#
# EXECUTION:
# From the project root directory ('/'), execute:
# python code/tests/test_collisions.py
#
# OUTPUT:
# A message on the terminal saying whether collisions exist.
#
# PARAMETERS:
# None.
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import hashlib
import torch
from utils.dataset import load_data

def image_hash(img):
    return hashlib.sha256(img.numpy().tobytes()).hexdigest()

def test_collision(dataset):
    hashes = {}

    for i, img in enumerate(dataset.data):
        h = image_hash(img)
        if h in hashes:
            hashes[h].append(i)
        else:
            hashes[h] = [i]

    if (len(hashes) == len(dataset.data)):
        print("No collisions found")

    return len(hashes) == len(dataset.data)

def main():
    train, test = load_data()
    dataset = torch.cat([train.data, test.data])
    test_collision(dataset)

if __name__ == "__main__":
    main()
