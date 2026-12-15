# Description:
# Sanity check of the metric functions in utils/metrics.py,
# using a small 3-digit confusion matrix whose metrics were
# computed by hand.
#
# EXECUTION:
# From the project root directory ('/'), execute:
# python code/tests/test_metrics.py
#
# OUTPUT:
# One line per metric on the terminal, ending in ok or FAIL.
#
# PARAMETERS:
# None.
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from utils.metrics import (
    accuracy,
    confusion_matrix,
    f1_per_class,
    macro,
    precision_per_class,
    recall_per_class,
)

def labels_from_confusion(
    confusion: list[list[int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    y_true, y_pred = [], []
    for real, row in enumerate(confusion):
        for predicted, count in enumerate(row):
            y_true += [real] * count
            y_pred += [predicted] * count
    return torch.tensor(y_true), torch.tensor(y_pred)

def check(name: str, got: float, expected: float):
    is_ok = abs(got - expected) < 1e-4
    status = "ok" if is_ok else "FAIL"
    print(
        f"{name:<10} got={got:.4f}"
        f"  expected={expected:.4f}  {status}"
    )

def main():
    fake = [
        [50, 0, 2],
        [0, 48, 6],
        [1, 3, 44],
    ]
    y_true, y_pred = labels_from_confusion(fake)
    cm = confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        num_classes=3,
    )
    print(cm)

    expected_precision = [50 / 51, 48 / 51, 44 / 52]
    expected_recall = [50 / 52, 48 / 54, 44 / 48]
    pairs = zip(expected_precision, expected_recall)
    expected_f1 = [2 * p * r / (p + r) for p, r in pairs]

    check(
        name="matrix",
        got=float(cm.tolist() == fake),
        expected=1.0,
    )
    check(
        name="accuracy",
        got=accuracy(cm),
        expected=142 / 154,
    )
    check(
        name="precision",
        got=macro(precision_per_class(cm)),
        expected=sum(expected_precision) / 3,
    )
    check(
        name="recall",
        got=macro(recall_per_class(cm)),
        expected=sum(expected_recall) / 3,
    )
    check(
        name="f1",
        got=macro(f1_per_class(cm)),
        expected=sum(expected_f1) / 3,
    )


if __name__ == "__main__":
    main()
