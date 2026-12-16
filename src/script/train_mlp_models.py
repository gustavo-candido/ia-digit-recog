# Description:
# Trains every MLP architecture in CANDIDATES with the same
# hyperparameters and compares them on the validation set
# (section II). Used to choose the final MLP architecture.
#
# EXECUTION:
# From the project root directory ('/'), execute:
# python -m src.script.train_mlp_models
#
# CONFIG:
# The parameters are hardcoded on the variables below,
# just change from the defaults as you wish for a custom run:
# SEED          - seed for initial weights and batch order.
# EPOCHS        - number of training epochs.
# BATCH_SIZE    - images per SGD step.
# LEARNING_RATE - SGD step size.
# CANDIDATES    - hidden layer sizes of each architecture.
#
# OUTPUT:
# output/train_mlp_models.txt - loss per epoch and summary
#   table, also shown on the terminal while training.
# img/loss_<model>.png - train/validation loss curves.
# models/<model>.pt    - trained weights of each model.
#
# NOTE:
# The test set is not used here.
import torch
from src.utils.constants import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_SEED,
)
from src.utils.experiment import (
    get_device,
    prepare_loaders,
    print_config,
    print_summary,
    train_and_save,
)
from src.utils.mlp import MLP, architecture_name
from src.utils.output import write_output
from src.utils.paths import OUTPUT_DIR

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

def main():
    device = get_device()
    print_config(
        device=device,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
    )
    train_loader, validation_loader = prepare_loaders(
        batch_size=BATCH_SIZE,
    )

    results = []
    for hidden_layers in CANDIDATES:
        torch.manual_seed(SEED)
        model = MLP(hidden_layers).to(device)
        result = train_and_save(
            model=model,
            name=architecture_name(hidden_layers),
            title=f"MLP {hidden_layers}",
            train_loader=train_loader,
            validation_loader=validation_loader,
            device=device,
            epochs=EPOCHS,
            learning_rate=LEARNING_RATE,
        )
        results.append(result)

    print_summary(results)


if __name__ == "__main__":
    with write_output(
        path=OUTPUT_DIR / "train_mlp_models.txt",
        show_on_terminal=True,
    ):
        main()
