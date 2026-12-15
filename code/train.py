import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Subset
from dataset import (
    load_data,
    normalize,
    pixel_mean_std,
    split_validation_set,
)
from mlp import MLP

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

    for epoch in range(1, 4):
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
        print(f"epoch {epoch}:")
        print(f"  train loss      = {train_loss:.4f}")
        print(f"  validation loss = {validation_loss:.4f}")


if __name__ == "__main__":
    main()