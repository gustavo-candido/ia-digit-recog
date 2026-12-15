import time
import torch
from dataclasses import dataclass
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Subset
from dataset import (
    load_data,
    normalize,
    pixel_mean_std,
    split_validation_set,
)
from metrics import (
    ModelMetricsDTO,
    accuracy,
    confusion_matrix,
    f1_per_class,
    macro,
    precision_per_class,
    recall_per_class,
)
from mlp import MLP

@dataclass
class TrainingHistoryDTO:
    train_losses: list[float]
    validation_losses: list[float]
    seconds: float

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: Optimizer,
    device: str,
) -> float:
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = loss_fn(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.dataset)

@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: str,
) -> float:
    model.eval()
    total_loss = 0.0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = loss_fn(logits, labels)

        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.dataset)

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: Optimizer,
    device: str,
    epochs: int,
) -> TrainingHistoryDTO:
    train_losses = []
    validation_losses = []
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(
            model=model,
            loader=train_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
        )
        validation_loss = evaluate_loss(
            model=model,
            loader=validation_loader,
            loss_fn=loss_fn,
            device=device,
        )
        train_losses.append(train_loss)
        validation_losses.append(validation_loss)

        print(
            f"epoch {epoch:>3}"
            f"  train={train_loss:.4f}"
            f"  validation={validation_loss:.4f}"
        )

    seconds = time.perf_counter() - start
    return TrainingHistoryDTO(
        train_losses=train_losses,
        validation_losses=validation_losses,
        seconds=seconds,
    )

@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    all_true = []
    all_pred = []
    for images, labels in loader:
        images = images.to(device)

        logits = model(images)
        predicted = logits.argmax(dim=1)

        all_true.append(labels)
        all_pred.append(predicted.cpu())
    return torch.cat(all_true), torch.cat(all_pred)

def main():
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    torch.manual_seed(0)

    train, test = load_data()
    train_set, validation_set = split_validation_set(
        train=train,
        rate=0.1,
    )
    mean, std = pixel_mean_std(train_set)

    train_data = Subset(
        normalize(dataset=train_set, mean=mean, std=std),
        range(5000),
    )
    validation_data = normalize(
        dataset=validation_set,
        mean=mean,
        std=std,
    )

    train_loader = DataLoader(
        train_data,
        batch_size=64,
        shuffle=True,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=256,
    )
    test_data = normalize(dataset=test, mean=mean, std=std)
    test_loader = DataLoader(test_data, batch_size=256)

    model = MLP([128]).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    validation_loss = evaluate_loss(
        model=model,
        loader=validation_loader,
        loss_fn=loss_fn,
        device=device,
    )
    print(f"before: validation = {validation_loss:.4f}")

    history = train_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        epochs=5,
    )
    print(f"training time: {history.seconds:.1f} s")
    print(f"epochs stored: {len(history.train_losses)}")

    y_true, y_pred = predict(
        model=model,
        loader=test_loader,
        device=device,
    )
    cm = confusion_matrix(y_true, y_pred)
    results = ModelMetricsDTO(
        accuracy=accuracy(cm),
        precision=macro(precision_per_class(cm)),
        recall=macro(recall_per_class(cm)),
        f1=macro(f1_per_class(cm)),
        confusion=cm,
    )

    print("\n== test metrics ==")
    print(f"accuracy:  {results.accuracy:.4f}")
    print(f"precision: {results.precision:.4f}")
    print(f"recall:    {results.recall:.4f}")
    print(f"f1:        {results.f1:.4f}")
    print(results.confusion)

if __name__ == "__main__":
    main()