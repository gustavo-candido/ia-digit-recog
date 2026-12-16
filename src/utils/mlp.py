import torch
from torch import nn
from .constants import IMAGE_SIZE, NUM_CLASSES

INPUT_SIZE = IMAGE_SIZE * IMAGE_SIZE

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

def architecture_name(hidden_layers: list[int]) -> str:
    if not hidden_layers:
        return "mlp_0"
    return "mlp_" + "_".join(map(str, hidden_layers))
