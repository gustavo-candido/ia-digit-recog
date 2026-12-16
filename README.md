# ia-digit-recog

Handwritten digit recognition on MNIST with PyTorch, comparing a
fully connected network (MLP with softmax) to a small LeNet-style
convolutional network (CNN). Mini-project for the Artificial
Intelligence course.

## Results (test set, 10 000 images)

| model           | accuracy | F1 macro | errors | parameters | training time |
|-----------------|---------:|---------:|-------:|-----------:|--------------:|
| MLP [784, 128]  |   98.34% |   98.33% |    166 |    717 210 |         9.7 s |
| CNN (LeNet)     |   98.99% |   98.98% |    101 |     61 706 |        14.9 s |

Both networks use the same training: SGD, learning rate 0.1, batches of
64, 20 epochs. Training times were measured on the hardware below.

## Hardware

| component | model                                  |
|-----------|----------------------------------------|
| GPU       | NVIDIA GeForce RTX 5060 Ti             |
| CPU       | AMD Ryzen 9 7900X (12 cores, 24 threads) |
| RAM       | 32 GB                                  |
| OS        | Ubuntu 26.04.1 LTS                     |
| software  | PyTorch 2.15.0, torchvision 0.29.2, CUDA 13 |

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -r packages.txt
```

`packages.txt` pins the exact versions used, including the CUDA build of
PyTorch for Linux. On a machine without an NVIDIA GPU, installing
`torch`, `torchvision` and `matplotlib` is enough; the code runs on CPU,
only slower.

MNIST is downloaded into `data/` on the first run.

## Running

Every script is run as a module, from the repository root:

```
python -m src.script.describe_dataset     # section I: data description
python -m src.script.train_mlp_models     # section II: train MLP candidates
python -m src.script.evaluate_mlp_model   # section II: chosen MLP on test
python -m src.script.train_cnn_model      # section III: train the CNN
python -m src.script.evaluate_cnn_model   # section III: CNN on test
```

Each script describes its outputs and settings in the comment block at
the top of the file. Training parameters start from the defaults in
`src/utils/constants.py` and can be overwritten at the top of each
training script.

Sanity checks:

```
python -m src.tests.test_collisions   # no image repeated in train/test
python -m src.tests.test_metrics      # metrics against a hand-computed case
python -m src.tests.test_mlp          # MLP shapes and parameter counts
python -m src.tests.test_cnn          # CNN shapes and parameter counts
python -m src.tests.test_train        # quick training run
```

## Structure

```
src/
  script/   scripts that produce the results of each section
  tests/    sanity checks
  utils/    shared code: data, models, training, metrics, plots
output/     text output of each script
img/        figures (examples, loss curves, confusion matrices)
models/     trained weights (.pt)
data/       MNIST
```

## Reproducibility

The validation split and the training use fixed seeds, so the MLP
results are identical across runs on the same machine. On GPU, the CNN
may vary slightly between runs, because some convolution algorithms are
not deterministic.