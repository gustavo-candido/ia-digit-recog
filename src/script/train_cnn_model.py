# Description:
# Trains the LeNet-style CNN (section III) with the same
# training parameters as the MLP, so that the two can be
# compared fairly.
#
# EXECUTION:
# From the project root directory ('/'), execute:
# python -m src.script.train_cnn_model
#
# OUTPUT:
# output/train_cnn_model.txt - loss per epoch and summary,
#   also shown on the terminal while training.
# img/loss_cnn.png - train/validation loss curves.
# models/cnn.pt    - trained weights.
#
# CONFIG:
# The variables below the imports. They start with the
# project defaults from src/utils/constants.py; overwrite
# them here to experiment with this script only.
# SEED          - seed for initial weights and batch order.
# EPOCHS        - number of training epochs.
# BATCH_SIZE    - images per SGD step.
# LEARNING_RATE - SGD step size.
#
# NOTE:
# The test set is not used here.
import torch
from torch import nn
from torch.utils.data import DataLoader
from src.utils.cnn import CNN
from src.utils.constants import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_SEED,
    EVALUATION_BATCH_SIZE,
    VALIDATION_RATE,
)
from src.utils.dataset import (
    load_data,
    normalize,
    pixel_mean_std,
    split_validation_set,
)
from src.utils.display import plot_losses
from src.utils.metrics import accuracy, confusion_matrix
from src.utils.model_info import count_parameters
from src.utils.output import write_output
from src.utils.paths import IMG_DIR, MODELS_DIR, OUTPUT_DIR
from src.utils.train import predict, train_model

SEED = DEFAULT_SEED
EPOCHS = DEFAULT_EPOCHS
BATCH_SIZE = DEFAULT_BATCH_SIZE
LEARNING_RATE = DEFAULT_LEARNING_RATE
MODEL_NAME = "cnn"

def print_summary(
    parameters: int,
    validation_losses: list[float],
    validation_accuracy: float,
    seconds: float,
):
    min_loss = min(validation_losses)
    min_epoch = validation_losses.index(min_loss) + 1

    print("\n== summary (validation) ==")
    print(f"parameters:      {parameters}")
    print(f"final val. loss: {validation_losses[-1]:.4f}")
    print(f"min val. loss:   {min_loss:.4f}")
    print(f"min @ epoch:     {min_epoch}")
    print(f"accuracy:        {validation_accuracy:.4f}")
    print(f"training time:   {seconds:.1f}s")

def main():
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    print(f"device: {device}")
    print(
        f"epochs={EPOCHS} batch={BATCH_SIZE}"
        f" lr={LEARNING_RATE}"
    )

    train, test = load_data()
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
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=EVALUATION_BATCH_SIZE,
    )

    torch.manual_seed(SEED)
    model = CNN().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    print(f"\n== {MODEL_NAME} ==")
    history = train_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        loss_fn=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        device=device,
        epochs=EPOCHS,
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
        title="CNN (LeNet)",
        path=IMG_DIR / f"loss_{MODEL_NAME}.png",
    )

    MODELS_DIR.mkdir(exist_ok=True)
    torch.save(
        model.state_dict(),
        MODELS_DIR / f"{MODEL_NAME}.pt",
    )

    print_summary(
        parameters=count_parameters(model),
        validation_losses=history.validation_losses,
        validation_accuracy=validation_accuracy,
        seconds=history.seconds,
    )


if __name__ == "__main__":
    with write_output(
        path=OUTPUT_DIR / "train_cnn_model.txt",
        show_on_terminal=True,
    ):
        main()
