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
from src.utils.cnn import CNN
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
from src.utils.output import write_output
from src.utils.paths import OUTPUT_DIR

SEED = DEFAULT_SEED
EPOCHS = DEFAULT_EPOCHS
BATCH_SIZE = DEFAULT_BATCH_SIZE
LEARNING_RATE = DEFAULT_LEARNING_RATE
MODEL_NAME = "cnn"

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

    torch.manual_seed(SEED)
    model = CNN().to(device)
    result = train_and_save(
        model=model,
        name=MODEL_NAME,
        title="CNN (LeNet)",
        train_loader=train_loader,
        validation_loader=validation_loader,
        device=device,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
    )

    print_summary([result])


if __name__ == "__main__":
    with write_output(
        path=OUTPUT_DIR / "train_cnn_model.txt",
        show_on_terminal=True,
    ):
        main()
