import torch
from dataclasses import dataclass
from .constants import NUM_CLASSES

@dataclass
class ModelMetricsDTO:
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion: torch.Tensor

def confusion_matrix(
        y_true: torch.Tensor,
        y_pred: torch.Tensor,
        num_classes: int = NUM_CLASSES
    ) -> torch.Tensor:
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for real, predicted in zip(y_true.tolist(), y_pred.tolist()):
        confusion[real, predicted] += 1
    return confusion

def accuracy(confusion: torch.Tensor) -> float:
    return (confusion.trace() / confusion.sum()).item()

def precision_per_class(confusion: torch.Tensor) -> torch.Tensor:
    return confusion.diag().float() / confusion.sum(dim=0).float()

def recall_per_class(confusion: torch.Tensor) -> torch.Tensor:
    return confusion.diag().float() / confusion.sum(dim=1).float()

def f1_per_class(confusion: torch.Tensor) -> torch.Tensor:
    precision = precision_per_class(confusion)
    recall = recall_per_class(confusion)
    return 2 * precision * recall / (precision + recall)

def macro(per_class: torch.Tensor) -> float:
    return per_class.mean().item()

def most_confused_pairs(
    confusion: torch.Tensor,
    top: int = 10,
) -> list[tuple[int, int, int]]:
    pairs = []
    num_classes = confusion.shape[0]
    for real in range(num_classes):
        for predicted in range(num_classes):
            if real == predicted:
                continue
            count = confusion[real, predicted].item()
            pairs.append((count, real, predicted))
    pairs.sort(reverse=True)
    return pairs[:top]
