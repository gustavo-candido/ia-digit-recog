import torch
from torch import nn
from torch.utils.data import DataLoader
from .constants import (
    EVALUATION_BATCH_SIZE,
    VALIDATION_RATE,
)
from .dataset import (
    load_data,
    normalize,
    pixel_mean_std,
    split_validation_set,
)
from .display import plot_confusion, plot_losses
from .metrics import (
    ModelMetricsDTO,
    accuracy,
    confusion_matrix,
    f1_per_class,
    macro,
    most_confused_pairs,
    precision_per_class,
    recall_per_class,
)
from .model_info import count_parameters
from .paths import IMG_DIR, MODELS_DIR
from .train import predict, train_model

def get_device() -> str:
    use_cuda = torch.cuda.is_available()
    return "cuda" if use_cuda else "cpu"

def print_config(
    device: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
):
    print(f"device: {device}")
    print(
        f"epochs={epochs} batch={batch_size}"
        f" lr={learning_rate}"
    )

def prepare_loaders(
    batch_size: int,
) -> tuple[DataLoader, DataLoader]:
    train, _ = load_data()
    train_set, validation_set = split_validation_set(
        train=train,
        rate=VALIDATION_RATE,
    )
    mean, std = pixel_mean_std(train_set)

    train_data = normalize(
        dataset=train_set,
        mean=mean,
        std=std,
    )
    validation_data = normalize(
        dataset=validation_set,
        mean=mean,
        std=std,
    )

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=EVALUATION_BATCH_SIZE,
    )
    return train_loader, validation_loader

def prepare_test_loader() -> DataLoader:
    train, test = load_data()
    train_set, _ = split_validation_set(
        train=train,
        rate=VALIDATION_RATE,
    )
    mean, std = pixel_mean_std(train_set)
    test_data = normalize(dataset=test, mean=mean, std=std)
    return DataLoader(
        test_data,
        batch_size=EVALUATION_BATCH_SIZE,
    )

def train_and_save(
    model: nn.Module,
    name: str,
    title: str,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: str,
    epochs: int,
    learning_rate: float,
) -> dict:
    print(f"\n== {name} ==")
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
    )
    history = train_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        loss_fn=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        device=device,
        epochs=epochs,
    )

    y_true, y_pred = predict(
        model=model,
        loader=validation_loader,
        device=device,
    )
    validation_accuracy = accuracy(
        confusion_matrix(y_true, y_pred),
    )

    plot_losses(
        train_losses=history.train_losses,
        validation_losses=history.validation_losses,
        title=title,
        path=IMG_DIR / f"loss_{name}.png",
    )

    MODELS_DIR.mkdir(exist_ok=True)
    torch.save(
        model.state_dict(),
        MODELS_DIR / f"{name}.pt",
    )

    losses = history.validation_losses
    min_loss = min(losses)
    return {
        "name": name,
        "parameters": count_parameters(model),
        "final_validation_loss": losses[-1],
        "min_validation_loss": min_loss,
        "min_epoch": losses.index(min_loss) + 1,
        "accuracy": validation_accuracy,
        "seconds": history.seconds,
    }

def print_summary(results: list[dict]):
    print("\n== summary (validation) ==")
    print(
        f"{'model':<14}{'params':>9}"
        f"{'final val. loss':>17}{'min':>8}{'@ep':>5}"
        f"{'acc':>8}{'time':>7}"
    )
    for r in results:
        print(
            f"{r['name']:<14}{r['parameters']:>9}"
            f"{r['final_validation_loss']:>17.4f}"
            f"{r['min_validation_loss']:>8.4f}"
            f"{r['min_epoch']:>5}"
            f"{r['accuracy']:>8.4f}{r['seconds']:>6.1f}s"
        )

def load_weights(
    model: nn.Module,
    name: str,
    device: str,
) -> nn.Module:
    path = MODELS_DIR / f"{name}.pt"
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

def evaluate_and_report(
    model: nn.Module,
    name: str,
    title: str,
    test_loader: DataLoader,
    device: str,
) -> ModelMetricsDTO:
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

    print(f"model: {name}")
    print(f"parameters: {count_parameters(model)}")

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
        title=title,
        path=IMG_DIR / f"confusion_{name}.png",
    )
    return results
