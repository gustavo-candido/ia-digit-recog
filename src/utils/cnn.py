import torch
from torch import nn
from .constants import (
    GRAYSCALE_CHANNELS,
    IMAGE_SIZE,
    NUM_CLASSES,
)

# Hyperparameters (REF: LeNet-5, LeCun et al. (1998)):
POOL_SIZE = 2
KERNEL_SIZE = 5
CONV_L1_FILTERS = 6
CONV_L2_FILTERS = 16
HIDDEN_L1_SIZE = 120
HIDDEN_L2_SIZE = 84
SAME_SIZE_PADDING = KERNEL_SIZE // 2

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(
                in_channels=GRAYSCALE_CHANNELS,
                out_channels=CONV_L1_FILTERS,
                kernel_size=KERNEL_SIZE,
                padding=SAME_SIZE_PADDING,
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=POOL_SIZE),
            nn.Conv2d(
                in_channels=CONV_L1_FILTERS,
                out_channels=CONV_L2_FILTERS,
                kernel_size=KERNEL_SIZE,
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=POOL_SIZE),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.features_size(), HIDDEN_L1_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_L1_SIZE, HIDDEN_L2_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_L2_SIZE, NUM_CLASSES),
        )

    @torch.no_grad()
    def features_size(self) -> int:
        blank = torch.zeros(
            1,
            GRAYSCALE_CHANNELS,
            IMAGE_SIZE,
            IMAGE_SIZE,
        )
        return self.features(blank).numel()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
