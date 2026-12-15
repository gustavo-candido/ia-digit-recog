import time
import torch
from dataclasses import dataclass
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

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
