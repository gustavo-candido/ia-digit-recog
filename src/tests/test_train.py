# Description:
# Quick sanity check of the training functions in
# utils/train.py: trains a small MLP for a few epochs on
# 5 000 training images and evaluates it on the test set.
#
# EXECUTION:
# From the project root directory ('/'), execute:
# python -m src.tests.test_train
#
# OUTPUT:
# Loss per epoch and test metrics on the terminal.
#
# NOTE:
# This is only a check that training works. The real
# experiment is train_mlp_models.py.
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from src.utils.dataset import (
    load_data,
    normalize,
    pixel_mean_std,
    split_validation_set,
)
from src.utils.constants import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    EVALUATION_BATCH_SIZE,
    VALIDATION_RATE,
)
from src.utils.metrics import (
    ModelMetricsDTO,
    accuracy,
    confusion_matrix,
    f1_per_class,
    macro,
    precision_per_class,
    recall_per_class,
)
from src.utils.mlp import MLP
from src.utils.train import (
    evaluate_loss,
    predict,
    train_model,
)

def main():
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    torch.manual_seed(0)

    train, test = load_data()
    train_set, validation_set = split_validation_set(
        train=train,
        rate=VALIDATION_RATE,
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
        batch_size=DEFAULT_BATCH_SIZE,
        shuffle=True,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=EVALUATION_BATCH_SIZE,
    )
    test_data = normalize(dataset=test, mean=mean, std=std)
    test_loader = DataLoader(
        test_data,
        batch_size=EVALUATION_BATCH_SIZE,
    )

    model = MLP([128]).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=DEFAULT_LEARNING_RATE,
    )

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