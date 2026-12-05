"""Rotated MNIST data, as specified in docs/protocol.md section 2.

Every image goes raw uint8 -> [0, 1] -> rotate (fill 0 = black background) -> normalise.
Positive angles rotate counter-clockwise.

Angles:
- training: a fresh draw from U[-30, 30] on every access, from the global torch RNG,
  so angles are resampled every epoch;
- validation and in-distribution test: one fixed angle per dataset position, drawn once
  from a dedicated seeded torch.Generator (seeds 1 and 2), independent of the global RNG;
- rotated test: every image at the same angle theta_k = 15 * k degrees.

Reproducibility of training DataLoaders (not built in this module yet): they must be
given a seeded ``torch.Generator`` (it fixes the shuffle order and the per-worker base
seeds that drive the fresh training angles) and a ``worker_init_fn`` that seeds any
other RNG used inside workers (numpy, ``random``).
"""

import json
from pathlib import Path

import torch
import torchvision
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
TEST_ANGLES = [15.0 * k for k in range(24)]
ANGLE_RANGE = (-30.0, 30.0)
SPLIT_SEED = 0
VAL_ANGLE_SEED = 1
IN_DIST_TEST_ANGLE_SEED = 2

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"
SPLIT_PATH = REPO_ROOT / "splits" / "mnist_split_seed0.json"


def bilinear_rotate(image, angle_deg):
    return TF.rotate(image, angle_deg, interpolation=InterpolationMode.BILINEAR, fill=0.0)


def rotate(image, angle_deg):
    """Rotate a raw [0, 1] image counter-clockwise; exact for multiples of 90 degrees."""
    if angle_deg % 90 == 0:
        quarter_turns = int(angle_deg // 90) % 4
        return torch.rot90(image, quarter_turns, dims=(-2, -1))
    return bilinear_rotate(image, angle_deg)


def normalise(image):
    return (image - MNIST_MEAN) / MNIST_STD


def load_mnist(train, root=DATA_ROOT):
    mnist = torchvision.datasets.MNIST(root=root, train=train, download=True)
    return mnist.data, mnist.targets


def fixed_angles(n, seed):
    generator = torch.Generator().manual_seed(seed)
    low, high = ANGLE_RANGE
    return torch.empty(n).uniform_(low, high, generator=generator)


def fresh_angle():
    low, high = ANGLE_RANGE
    return torch.empty(()).uniform_(low, high).item()


def make_split(n=60000, val_fraction=0.1, seed=SPLIT_SEED):
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(n, generator=generator)
    n_val = round(n * val_fraction)
    return {
        "seed": seed,
        "train": sorted(permutation[n_val:].tolist()),
        "val": sorted(permutation[:n_val].tolist()),
    }


def save_split(split, path=SPLIT_PATH):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; the split is fixed, not regenerated.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split))


def load_split(path=SPLIT_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; create it with scripts/make_split.py.")
    return json.loads(path.read_text())


class RotatedMNIST(Dataset):
    """MNIST with one rotation per item: ``angles[i]`` if given, else a fresh draw."""

    def __init__(self, images, labels, angles=None):
        if angles is not None and len(angles) != len(images):
            raise ValueError("need exactly one angle per image")
        self.images = images
        self.labels = labels
        self.angles = angles

    def __len__(self):
        return len(self.images)

    def angle_for(self, index):
        if self.angles is None:
            return fresh_angle()
        return float(self.angles[index])

    def __getitem__(self, index):
        raw = self.images[index].unsqueeze(0).float() / 255.0
        image = normalise(rotate(raw, self.angle_for(index)))
        return image, int(self.labels[index])


def _split_subset(name):
    images, labels = load_mnist(train=True)
    indices = torch.tensor(load_split()[name])
    return images[indices], labels[indices]


def train_dataset():
    images, labels = _split_subset("train")
    return RotatedMNIST(images, labels)


def val_dataset():
    images, labels = _split_subset("val")
    return RotatedMNIST(images, labels, fixed_angles(len(images), VAL_ANGLE_SEED))


def in_distribution_test_dataset():
    images, labels = load_mnist(train=False)
    return RotatedMNIST(images, labels, fixed_angles(len(images), IN_DIST_TEST_ANGLE_SEED))


def rotated_test_dataset(theta):
    images, labels = load_mnist(train=False)
    return RotatedMNIST(images, labels, torch.full((len(images),), float(theta)))
