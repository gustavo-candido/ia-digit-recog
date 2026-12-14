from pathlib import Path
from display import print_imgs
from dataset import load_data, digit_freq, first_index_of, pixel_mean_std, split_validation_set, ModelDataDTO, DataStatsDTO

IMG_DIR = Path(__file__).resolve().parent.parent / "img"

def print_digits_frequencies(train_counts, test_counts):
    train_total = sum(train_counts)
    test_total = sum(test_counts)

    print(f"{'digit':>5} {'train':>10} {'%':>10} {'test':>10} {'%':>10}")
    for digit, (tr, te) in enumerate(zip(train_counts, test_counts)):
        print(f"{digit:>5} {tr:>10} {tr / train_total:>10.2%} {te:>10} {te / test_total:>10.2%}")
    print(f"{'total':>5} {train_total:>10} {1:>10.2%} {test_total:>10} {1:>10.2%}")

def summarize_data(train, test):
    print("== class counts ==")
    print_digits_frequencies(digit_freq(train), digit_freq(test))

    mean, std = pixel_mean_std(train)
    print("\n== pixel statistics ==")
    print(f"mean (norm): {mean:.4f}")
    print(f"std (norm):  {std:.4f}")

def main():
    train, test = load_data()
    train_set, validation_set = split_validation_set(train, 0.1)
    data = ModelDataDTO(train_set, validation_set, test)

    mean, std = pixel_mean_std(data.train_dataset)
    stats = DataStatsDTO(
        digit_freq(data.train_dataset),
        digit_freq(data.validation_dataset),
        digit_freq(data.test_dataset),
        mean,
        std,
    )

    print(f"train: {len(data.train_dataset)}  validation: {len(data.validation_dataset)}  test: {len(data.test_dataset)}\n")
    summarize_data(data.train_dataset, data.test_dataset)

    print()
    print_imgs(data.train_dataset, first_index_of(data.train_dataset, range(5)), IMG_DIR / "examples.png")


if __name__ == "__main__":
    main()