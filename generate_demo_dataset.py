"""Генератор демонстраційного набору синтетичних зображень.

Створює 20 зображень роздільною здатністю від 128x128 до 256x256 з різними
колірними палітрами (кольорові смуги, градієнти, плями) і шумом. Набір
призначений для швидкої перевірки програми, коли власних зображень немає::

    python generate_demo_dataset.py --output ./dataset --count 20

Генератор детермінований: з однаковим ``--seed`` створюється той самий набір.
"""

import argparse
import os

import numpy as np
from PIL import Image


def _random_palette(rng, size):
    return rng.integers(20, 236, size=(size, 3)).astype(np.float64)


def _stripes(rng, width, height):
    palette = _random_palette(rng, int(rng.integers(3, 7)))
    edges = np.sort(rng.integers(1, width, size=len(palette) - 1))
    index = np.searchsorted(edges, np.arange(width), side="right")
    return np.repeat(palette[index][None, :, :], height, axis=0)


def _gradient(rng, width, height):
    start, end = _random_palette(rng, 2)
    ramp = np.linspace(0.0, 1.0, width)[None, :, None]
    if rng.random() < 0.5:
        ramp = np.linspace(0.0, 1.0, height)[:, None, None]
    return start + (end - start) * np.broadcast_to(ramp, (height, width, 1))


def _blobs(rng, width, height):
    palette = _random_palette(rng, int(rng.integers(3, 6)))
    centers = np.column_stack([rng.integers(0, width, len(palette)),
                               rng.integers(0, height, len(palette))])
    ys, xs = np.mgrid[0:height, 0:width]
    distance = ((xs[..., None] - centers[:, 0]) ** 2
                + (ys[..., None] - centers[:, 1]) ** 2)
    return palette[distance.argmin(axis=2)]


def generate(output_dir, count=20, seed=2026):
    """Створює ``count`` PNG-файлів у каталозі ``output_dir``."""
    rng = np.random.default_rng(seed)
    os.makedirs(output_dir, exist_ok=True)
    makers = (_stripes, _gradient, _blobs)
    for index in range(count):
        size = int(rng.integers(128, 257))
        base = makers[index % len(makers)](rng, size, size)
        noisy = base + rng.normal(0.0, float(rng.uniform(4, 14)), base.shape)
        image = Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8), "RGB")
        image.save(os.path.join(output_dir, "demo_%02d.png" % (index + 1)))
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="./dataset",
                        help="каталог для зображень "
                             "(за замовчуванням %(default)s)")
    parser.add_argument("--count", type=int, default=20,
                        help="кількість зображень "
                             "(за замовчуванням %(default)s)")
    parser.add_argument("--seed", type=int, default=2026,
                        help="зерно генератора "
                             "(за замовчуванням %(default)s)")
    args = parser.parse_args()
    created = generate(args.output, args.count, args.seed)
    print("Створено %d зображень у %s" % (created, args.output))


if __name__ == "__main__":
    main()
