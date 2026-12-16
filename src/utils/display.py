import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from pathlib import Path
from PIL import Image
from .constants import IMAGE_SIZE, MAX_PIXEL_VALUE
from .dataset import get_sample

def pixel_color(value, layer):
    return f"\x1b[{layer};2;{value};{value};{value}m"

def render_image(img):
    lines = []
    for row in range(0, img.shape[0], 2):
        top = img[row]
        bottom = img[row + 1]
        cells = [
            pixel_color(t, 38) + pixel_color(b, 48) + "▀"
            for t, b in zip(top, bottom)
        ]
        lines.append("".join(cells) + "\x1b[0m")
    return "\n".join(lines)

def save_png(images, path, scale=4, gap=2):
    separator = np.full(
        shape=(IMAGE_SIZE, gap),
        fill_value=MAX_PIXEL_VALUE,
        dtype=np.uint8,
    )
    columns = []
    for img in images:
        columns += [img, separator]
    strip = np.hstack(columns[:-1])

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    picture = Image.fromarray(strip)
    picture.resize((strip.shape[1] * scale, strip.shape[0] * scale), Image.NEAREST).save(path)

def print_imgs(dataset, indices, path):
    samples = [get_sample(dataset, i) for i in indices]

    rendered = [render_image(img).split("\n") for img, _ in samples]
    for row in zip(*rendered):
        print("  ".join(row))
    print("  ".join(f"{label:^{IMAGE_SIZE}}" for _, label in samples))

    save_png([img for img, _ in samples], path)

def plot_losses(
    train_losses: list[float],
    validation_losses: list[float],
    title: str,
    path: Path,
):
    epochs = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(epochs, train_losses, label="treino")
    ax.plot(epochs, validation_losses, label="validação")
    ax.set_xlabel("época")
    ax.set_ylabel("perda (entropia cruzada)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

def plot_confusion(
    confusion: np.ndarray,
    title: str,
    path: Path,
):
    num_classes = confusion.shape[0]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(confusion, cmap="Blues")

    threshold = confusion.max() / 2
    for real in range(num_classes):
        for predicted in range(num_classes):
            value = confusion[real, predicted]
            is_dark = value > threshold
            color = "white" if is_dark else "black"
            ax.text(
                predicted,
                real,
                str(value),
                ha="center",
                va="center",
                fontsize=7,
                color=color,
            )

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xlabel("dígito previsto")
    ax.set_ylabel("dígito real")
    ax.set_title(title)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
