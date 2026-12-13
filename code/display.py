import torch.nn.functional as F
from pathlib import Path
from dataset import get_sample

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


def print_img(dataset, index):
    img, label = get_sample(dataset, index)
    print(render_image(img))
    print(f"index: {index}  label: {label}")

