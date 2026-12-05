"""Sanity gate 3 (docs/protocol.md section 9): every model overfits 256 fixed examples."""

import pytest
import torch
from torch.utils.data import DataLoader

from equidistill.data import RotatedMNIST, fixed_angles, load_mnist, load_split
from equidistill.models import TeacherG, count_parameters, student, teacher_n

N_EXAMPLES = 256
ANGLE_SEED = 3
MODEL_SEED = 0
LEARNING_RATE = 1e-3
MAX_STEPS = 300
TARGET_ACCURACY = 0.99

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_FACTORIES = {"TeacherG": TeacherG, "student S": student, "teacher N": teacher_n}


@pytest.fixture(scope="module")
def batch():
    images, labels = load_mnist(train=True)
    indices = torch.tensor(load_split()["train"][:N_EXAMPLES])
    dataset = RotatedMNIST(
        images[indices], labels[indices], fixed_angles(N_EXAMPLES, seed=ANGLE_SEED)
    )
    x, y = next(iter(DataLoader(dataset, batch_size=N_EXAMPLES, shuffle=False)))
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def eval_accuracy(model, x, y):
    model.eval()
    accuracy = (model(x).argmax(dim=1) == y).float().mean().item()
    model.train()
    return accuracy


def overfit(model, x, y):
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    model.train()
    for step in range(1, MAX_STEPS + 1):
        optimiser.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimiser.step()
        accuracy = eval_accuracy(model, x, y)
        if accuracy >= TARGET_ACCURACY:
            return step, loss.item(), accuracy
    return None, loss.item(), accuracy


def peak_memory_mb():
    if DEVICE.type != "cuda":
        return float("nan")
    return torch.cuda.max_memory_allocated() / 2**20


@pytest.mark.parametrize("name", MODEL_FACTORIES)
def test_overfits_256_examples(name, batch):
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(MODEL_SEED)
    model = MODEL_FACTORIES[name]().to(DEVICE)

    steps, final_loss, accuracy = overfit(model, *batch)

    steps_text = str(steps) if steps is not None else f">{MAX_STEPS}"
    print(
        f"\n{'model':<12}{'params':>10}{'steps':>8}{'final loss':>12}"
        f"{'eval acc':>10}{'peak MB':>10}\n"
        f"{name:<12}{count_parameters(model):>10}{steps_text:>8}{final_loss:>12.4e}"
        f"{accuracy:>10.4f}{peak_memory_mb():>10.1f}"
    )
    assert accuracy >= TARGET_ACCURACY
