# Description:
# Sanity check of the MLP class in utils/mlp.py: builds a
# few architectures, runs random images through them and
# prints the layers, the parameter count and the output
# shape, checking that the softmax probabilities sum to 1.
#
# EXECUTION:
# From the project root directory ('/'), execute:
# python code/tests/test_mlp.py
#
# OUTPUT:
# Architecture details on the terminal.
#
# PARAMETERS:
# None.
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from utils.mlp import MLP, count_parameters

def main():
    fake_batch = torch.randn(4, 1, 28, 28)

    for hidden_layers in [[], [256], [256, 128]]:
        model = MLP(hidden_layers)
        logits = model(fake_batch)
        probabilities = torch.softmax(logits, dim=1)
        sums = probabilities.sum(dim=1).tolist()
        rounded = [round(total, 4) for total in sums]

        print(f"hidden={hidden_layers}")
        print(f"parameters={count_parameters(model)}")
        print(model.network)
        print(f"logits shape: {tuple(logits.shape)}")
        print(f"probability sums: {rounded}")
        print()


if __name__ == "__main__":
    main()
