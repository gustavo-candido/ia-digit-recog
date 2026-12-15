import torch
from torch import nn

INPUT_SIZE = 28 * 28
NUM_CLASSES = 10

class MLP(nn.Module):
    def __init__(self, hidden_layers: list[int]):
        super().__init__()
        layers = [nn.Flatten()]
        size = INPUT_SIZE
        for hidden in hidden_layers:
            layers += [nn.Linear(size, hidden), nn.ReLU()]
            size = hidden
        layers.append(nn.Linear(size, NUM_CLASSES))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

def main():
    fake_batch = torch.randn(4, 1, 28, 28)

    for hidden_layers in [[], [256], [256, 128]]:
        model = MLP(hidden_layers)
        logits = model(fake_batch)
        probabilities = torch.softmax(logits, dim=1)

        print(f"hidden={hidden_layers}  parameters={count_parameters(model)}")
        print(model.network)
        print(f"logits shape: {tuple(logits.shape)}")
        print(f"probabilities sum per image: {[round(s, 4) for s in probabilities.sum(dim=1).tolist()]}\n")


if __name__ == "__main__":
    main()