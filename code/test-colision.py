import hashlib
import torch
from collections import defaultdict
from dataset import load_data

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