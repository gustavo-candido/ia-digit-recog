# Description:
# Sanity check of the CNN class in utils/cnn.py: runs random
# images through the network, printing the shape after each
# layer and the parameters of each layer, and checks that
# the softmax probabilities sum to 1.
#
# EXECUTION:
# From the project root directory ('/'), execute:
# python -m src.tests.test_cnn
import torch
from src.utils.constants import (
    GRAYSCALE_CHANNELS,
    IMAGE_SIZE,
)
from src.utils.cnn import CNN
from src.utils.model_info import count_parameters

def print_shapes(model: CNN, batch: torch.Tensor):
    print(f"{'input':<12} {tuple(batch.shape)}")
    x = batch
    layers = list(model.features) + list(model.classifier)
    for layer in layers:
        x = layer(x)
        name = type(layer).__name__
        print(f"{name:<12} {tuple(x.shape)}")

def print_parameters(model: CNN):
    for name, layer in model.named_modules():
        weights = layer.parameters(recurse=False)
        own = sum(p.numel() for p in weights)
        if own > 0:
            print(f"{name:<14} {own:>7}")
    print(f"{'total':<14} {count_parameters(model):>7}")

def main():
    fake_batch = torch.randn(
        4,
        GRAYSCALE_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
    )
    model = CNN()

    print("== shape after each layer ==")
    print_shapes(model, fake_batch)

    print("\n== parameters per layer ==")
    print_parameters(model)

    logits = model(fake_batch)
    probabilities = torch.softmax(logits, dim=1)
    sums = probabilities.sum(dim=1).tolist()
    rounded = [round(total, 4) for total in sums]
    print(f"\nlogits shape: {tuple(logits.shape)}")
    print(f"probability sums: {rounded}")


if __name__ == "__main__":
    main()