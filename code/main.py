from pathlib import Path

from dataset import load_data, digit_freq,pixel_mean_std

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
    summarize_data(train, test)


if __name__ == "__main__":
    main()