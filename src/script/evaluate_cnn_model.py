# Description:
# Evaluates the trained CNN on the test set (section III):
# accuracy, macro precision/recall/F1, metrics per digit,
# confusion matrix and the most confused pairs of digits.
#
# EXECUTION:
# From the project root directory ('/'), execute:
# python -m src.script.evaluate_cnn_model
#
# OUTPUT:
# output/evaluate_cnn_model.txt - test metrics.
# img/confusion_cnn.png - test confusion matrix.
#
# NOTE:
# Requires the weights saved by train_cnn_model.py.
from src.utils.cnn import CNN
from src.utils.experiment import (
    evaluate_and_report,
    get_device,
    load_weights,
    prepare_test_loader,
)
from src.utils.output import write_output
from src.utils.paths import OUTPUT_DIR

MODEL_NAME = "cnn"

def main():
    device = get_device()
    test_loader = prepare_test_loader()

    model = load_weights(
        model=CNN(),
        name=MODEL_NAME,
        device=device,
    )
    evaluate_and_report(
        model=model,
        name=MODEL_NAME,
        title="CNN (LeNet)",
        test_loader=test_loader,
        device=device,
    )


if __name__ == "__main__":
    with write_output(
        path=OUTPUT_DIR / "evaluate_cnn_model.txt",
        show_on_terminal=False,
    ):
        main()
