"""Sanity gate 1 (protocol section 9): 3 test digits at the 24 test angles, as a PNG grid.

Rows are digits, columns are angles 0, 15, ..., 345 degrees (counter-clockwise).
Check: upright at 0 degrees, the same digit along each row, black corners.
"""

import torch
from torchvision.utils import save_image

from equidistill.data import (
    MNIST_MEAN,
    MNIST_STD,
    REPO_ROOT,
    TEST_ANGLES,
    load_mnist,
    rotated_test_dataset,
)

DIGITS = (1, 4, 7)
OUTPUT_PATH = REPO_ROOT / "results" / "figures" / "check_rotations.png"


def first_index_of_each(labels, digits):
    return [int((labels == digit).nonzero()[0]) for digit in digits]


def unnormalise(image):
    return image * MNIST_STD + MNIST_MEAN


def rotated_rows(indices):
    datasets = [rotated_test_dataset(theta) for theta in TEST_ANGLES]
    return [[unnormalise(dataset[i][0]) for dataset in datasets] for i in indices]


def corner_values(image):
    return [image[0, row, col].item() for row in (0, -1) for col in (0, -1)]


def main():
    _, labels = load_mnist(train=False)
    indices = first_index_of_each(labels, DIGITS)
    rows = rotated_rows(indices)

    grid = torch.stack([image for row in rows for image in row])
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, OUTPUT_PATH, nrow=len(TEST_ANGLES), padding=2, pad_value=0.5)

    print(f"wrote {OUTPUT_PATH}")
    print(f"rows: digits {DIGITS} (test indices {indices})")
    print(f"columns (degrees): {[int(theta) for theta in TEST_ANGLES]}")
    column_45 = TEST_ANGLES.index(45.0)
    for digit, row in zip(DIGITS, rows):
        print(f"digit {digit} at 45 degrees, corner pixels (want 0): {corner_values(row[column_45])}")


if __name__ == "__main__":
    main()
