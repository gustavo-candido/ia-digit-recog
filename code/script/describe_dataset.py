# Description:
# Describes the MNIST data used in the project (section I):
# number of samples per digit in the train, validation and
# test sets, the pixel mean and standard deviation used in
# the normalization, and a few example images.
#
# EXECUTION:
# From the project root directory ('/'), execute:
# python code/script/describe_dataset.py
#
# OUTPUT:
# output/describe_dataset.txt - tables and statistics.
# img/digits-examples.png - examples of the digits 0 to 4.
#
# PARAMETERS:
# None.
#
# NOTE:
# MNIST is downloaded into data/ on the first run.
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.display import print_imgs, save_png
from utils.dataset import (
    get_sample,
    load_data,
    digit_freq,
    first_index_of,
    normalize,
    pixel_mean_std,
    split_validation_set,
    ModelDataDTO,
    DataStatsDTO,
)
from utils.output import write_output
from utils.paths import IMG_DIR, OUTPUT_DIR

def print_digits_frequencies(
    train_counts: list[int],
    validation_counts: list[int],
    test_counts: list[int],
):
    train_total = sum(train_counts)
    validation_total = sum(validation_counts)
    test_total = sum(test_counts)

    print(
        f"{'digit':>5}"
        f" {'train':>10} {'%':>10}"
        f" {'validation':>10} {'%':>10}"
        f" {'test':>10} {'%':>10}"
    )
    rows = zip(train_counts, validation_counts, test_counts)
    for digit, (tr, va, te) in enumerate(rows):
        print(
            f"{digit:>5} {tr:>10} {tr / train_total:>10.2%}"
            f" {va:>10} {va / validation_total:>10.2%}"
            f" {te:>10} {te / test_total:>10.2%}"
        )
    print(
        f"{'total':>5} {train_total:>10} {1:>10.2%}"
        f" {validation_total:>10} {1:>10.2%}"
        f" {test_total:>10} {1:>10.2%}"
    )

def summarize_data(stats):
    print("== class counts ==")
    print_digits_frequencies(
        train_counts=stats.train_freq,
        validation_counts=stats.validation_freq,
        test_counts=stats.test_freq,
    )

    print("\n== pixel statistics ==")
    print(f"mean (norm): {stats.mean:.4f}")
    print(f"std (norm):  {stats.std:.4f}")

def main():
    train, test = load_data()
    train_set, validation_set = split_validation_set(
        train=train,
        rate=0.1,
    )
    data = ModelDataDTO(
        train_dataset=train_set,
        validation_dataset=validation_set,
        test_dataset=test,
    )

    mean, std = pixel_mean_std(data.train_dataset)
    stats = DataStatsDTO(
        train_freq=digit_freq(data.train_dataset),
        validation_freq=digit_freq(data.validation_dataset),
        test_freq=digit_freq(data.test_dataset),
        mean=mean,
        std=std,
    )

    print(f"train: {len(data.train_dataset)}")
    print(f"validation: {len(data.validation_dataset)}")
    print(f"test: {len(data.test_dataset)}\n")

    summarize_data(stats)

    print()
    indices = first_index_of(data.train_dataset, range(5))
    images = [
        get_sample(data.train_dataset, index)[0]
        for index in indices
    ]
    image_path = IMG_DIR / "digits-examples.png"
    
    save_png(images=images, path=image_path)

    print("Check images digits-examples on " + str(IMG_DIR / "digits-examples.png"))
    # print_imgs(
    #     dataset=data.train_dataset,
    #     indices=indices,
    #     path=IMG_DIR / "digits-examples.png",
    # )

    normalized = ModelDataDTO(
        train_dataset=normalize(
            dataset=data.train_dataset,
            mean=stats.mean,
            std=stats.std,
        ),
        validation_dataset=normalize(
            dataset=data.validation_dataset,
            mean=stats.mean,
            std=stats.std,
        ),
        test_dataset=normalize(
            dataset=data.test_dataset,
            mean=stats.mean,
            std=stats.std,
        ),
    )

    images, labels = normalized.train_dataset.tensors
    print("\n== after normalization (train) ==")
    print(f"shape: {tuple(images.shape)}")
    print(f"mean: {images.mean().item():.4f}")
    print(f"std:  {images.std().item():.4f}")
    print(f"min:  {images.min().item():.4f}")
    print(f"max:  {images.max().item():.4f}")


if __name__ == "__main__":
    with write_output(
        path=OUTPUT_DIR / "describe_dataset.txt",
        show_on_terminal=False,
    ):
        main()
