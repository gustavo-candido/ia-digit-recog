import torch
from dataclasses import dataclass

NUM_CLASSES = 10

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

def labels_from_confusion(confusion: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    y_true, y_pred = [], []
    for real, row in enumerate(confusion):
        for predicted, count in enumerate(row):
            y_true += [real] * count
            y_pred += [predicted] * count
    return torch.tensor(y_true), torch.tensor(y_pred)

def check(name: str, got: float, expected: float):
    status = "ok" if abs(got - expected) < 1e-4 else "FAIL"
    print(f"{name:<10} got={got:.4f}  expected={expected:.4f}  {status}")

def main():
    fake = [
        [50, 0, 2],
        [0, 48, 6],
        [1, 3, 44],
    ]
    y_true, y_pred = labels_from_confusion(fake)
    cm = confusion_matrix(y_true, y_pred, num_classes=3)
    print(cm)

    expected_precision = [50 / 51, 48 / 51, 44 / 52]
    expected_recall = [50 / 52, 48 / 54, 44 / 48]
    expected_f1 = [2 * p * r / (p + r) for p, r in zip(expected_precision, expected_recall)]

    check("matrix", float(cm.tolist() == fake), 1.0)
    check("accuracy", accuracy(cm), 142 / 154)
    check("precision", macro(precision_per_class(cm)), sum(expected_precision) / 3)
    check("recall", macro(recall_per_class(cm)), sum(expected_recall) / 3)
    check("f1", macro(f1_per_class(cm)), sum(expected_f1) / 3)


if __name__ == "__main__":
    main()