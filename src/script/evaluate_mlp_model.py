# Description:
# Evaluates the chosen MLP on the test set (section II):
# accuracy, macro precision/recall/F1, metrics per digit,
# confusion matrix and the most confused pairs of digits.
#
# EXECUTION:
# From the project root directory ('/'), execute:
# python -m src.script.evaluate_mlp_model
#
# CONFIG:
# To evaluate another architecture, change the variable
# below after generating its weights with
# train_mlp_models.py. The output of that script,
# train_mlp_models.txt, lists the available models and
# their validation results.
# HIDDEN_LAYERS - hidden layer sizes of the chosen model.
#                 The weights are read from models/ using
#                 the same name train_mlp_models.py saved.
#
# OUTPUT:
# output/evaluate_mlp_model.txt - test metrics.
# img/confusion_<model>.png - test confusion matrix.
#
# NOTE:
# Requires the weights saved by train_mlp_models.py.
# Run it only once the architecture is chosen.
from src.utils.experiment import (
    evaluate_and_report,
    get_device,
    load_weights,
    prepare_test_loader,
)
from src.utils.mlp import MLP, architecture_name
from src.utils.output import write_output
from src.utils.paths import OUTPUT_DIR
from src.utils.constants import TOP_MODEL_HIDDEN_LAYERS

HIDDEN_LAYERS = TOP_MODEL_HIDDEN_LAYERS

def main():
    model_name = architecture_name(HIDDEN_LAYERS)
    device = get_device()
    test_loader = prepare_test_loader()

    model = load_weights(
        model=MLP(HIDDEN_LAYERS),
        name=model_name,
        device=device,
    )
    evaluate_and_report(
        model=model,
        name=model_name,
        title=f"MLP {HIDDEN_LAYERS} (candidato)",
        test_loader=test_loader,
        device=device,
    )


if __name__ == "__main__":
    with write_output(
        path=OUTPUT_DIR / "evaluate_mlp_model.txt",
        show_on_terminal=False,
    ):
        main()
