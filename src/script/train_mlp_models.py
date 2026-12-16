# Description:
# Trains every MLP architecture in CANDIDATES with the same
# hyperparameters and compares them on the validation set
# (section II). Used to choose the final MLP architecture.
#
# EXECUTION:
# From the project root directory ('/'), execute:
# python -m src.script.train_mlp_models
#
# OUTPUT:
# output/train_mlp_models.txt - loss per epoch and summary
#   table, also shown on the terminal while training.
# img/loss_<model>.png - train/validation loss curves.
# models/<model>.pt    - trained weights of each model.
#
# CONFIG:
# The training parameters are hardcoded on the variables below:
# SEED          - seed for initial weights and batch order.
# EPOCHS        - number of training epochs.
# BATCH_SIZE    - images per SGD step.
# LEARNING_RATE - SGD step size.
# CANDIDATES    - hidden layer sizes of each architecture.
#
# NOTE:
# The test set is not used here.
import torch
from torch import nn
from torch.utils.data import DataLoader
from src.utils.dataset import (
    load_data,
    normalize,
    pixel_mean_std,
    split_validation_set,
)
from src.utils.display import plot_losses
from src.utils.metrics import accuracy, confusion_matrix
from src.utils.mlp import MLP, architecture_name
from src.utils.model_info import count_parameters
from src.utils.train import predict, train_model
from src.utils.constants import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_SEED,
    EVALUATION_BATCH_SIZE,
    VALIDATION_RATE,
)
from src.utils.output import write_output
from src.utils.paths import IMG_DIR, MODELS_DIR, OUTPUT_DIR

SEED = DEFAULT_SEED
EPOCHS = DEFAULT_EPOCHS
BATCH_SIZE = DEFAULT_BATCH_SIZE
LEARNING_RATE = DEFAULT_LEARNING_RATE
CANDIDATES = [
    [],
    [128],
    [256],
    [784],
    [256, 128],
    [512, 256],
    [784, 128],
    [784, 256],
]

def run_candidate(
    hidden_layers: list[int],
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: str,
) -> dict:
    name = architecture_name(hidden_layers)
    print(f"\n== {name} (hidden={hidden_layers}) ==")

    torch.manual_seed(SEED)
    model = MLP(hidden_layers).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
    )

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
        title=f"MLP {hidden_layers}",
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

    results = []
    for hidden_layers in CANDIDATES:
        result = run_candidate(
            hidden_layers=hidden_layers,
            train_loader=train_loader,
            validation_loader=validation_loader,
            device=device,
        )
        results.append(result)

    print_summary(results)


if __name__ == "__main__":
    with write_output(
        path=OUTPUT_DIR / "train_mlp_models.txt",
        show_on_terminal=True,
    ):
        main()
