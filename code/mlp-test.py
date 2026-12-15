from pathlib import Path
import torch
from torch.utils.data import DataLoader
from dataset import (
    load_data,
    normalize,
    pixel_mean_std,
    split_validation_set,
)
from display import plot_confusion
from metrics import (
    ModelMetricsDTO,
    accuracy,
    confusion_matrix,
    f1_per_class,
    macro,
    most_confused_pairs,
    precision_per_class,
    recall_per_class,
)
from mlp import MLP, count_parameters
from train import predict

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "img"
MODELS_DIR = ROOT / "models"

HIDDEN_LAYERS = [784, 128]
MODEL_NAME = "mlp_784_128"

def load_model(
    hidden_layers: list[int],
    path: Path,
    device: str,
) -> MLP:
    model = MLP(hidden_layers)
    weights = torch.load(path, map_location=device)
    model.load_state_dict(weights)
    return model.to(device)

def print_per_class(
    precision: torch.Tensor,
    recall: torch.Tensor,
    f1: torch.Tensor,
):
    print(f"{'digit':>5}{'prec':>8}{'rec':>8}{'f1':>8}")
    for digit in range(len(precision)):
        print(
            f"{digit:>5}"
            f"{precision[digit].item():>8.4f}"
            f"{recall[digit].item():>8.4f}"
            f"{f1[digit].item():>8.4f}"
        )

def main():
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"

    train, test = load_data()
    train_set, _ = split_validation_set(
        train=train,
        rate=0.1,
    )
    mean, std = pixel_mean_std(train_set)
    test_data = normalize(dataset=test, mean=mean, std=std)
    test_loader = DataLoader(test_data, batch_size=256)

    model = load_model(
        hidden_layers=HIDDEN_LAYERS,
        path=MODELS_DIR / f"{MODEL_NAME}.pt",
        device=device,
    )
    print(f"model: {MODEL_NAME} (hidden={HIDDEN_LAYERS})")
    print(f"parameters: {count_parameters(model)}")

    y_true, y_pred = predict(
        model=model,
        loader=test_loader,
        device=device,
    )
    cm = confusion_matrix(y_true, y_pred)
    precision = precision_per_class(cm)
    recall = recall_per_class(cm)
    f1 = f1_per_class(cm)

    results = ModelMetricsDTO(
        accuracy=accuracy(cm),
        precision=macro(precision),
        recall=macro(recall),
        f1=macro(f1),
        confusion=cm,
    )

    print("\n== test (macro) ==")
    print(f"accuracy:  {results.accuracy:.4f}")
    print(f"precision: {results.precision:.4f}")
    print(f"recall:    {results.recall:.4f}")
    print(f"f1:        {results.f1:.4f}")

    print("\n== test (per digit) ==")
    print_per_class(
        precision=precision,
        recall=recall,
        f1=f1,
    )

    print("\n== confusion matrix ==")
    print(results.confusion)

    print("\n== most confused (real -> predicted) ==")
    for count, real, predicted in most_confused_pairs(cm):
        print(f"{real} -> {predicted}: {count}")

    plot_confusion(
        confusion=cm.numpy(),
        title=f"MLP {HIDDEN_LAYERS} (candidato)",
        path=IMG_DIR / f"confusion_{MODEL_NAME}.png",
    )


if __name__ == "__main__":
    main()