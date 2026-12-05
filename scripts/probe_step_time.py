"""Time per training step and peak GPU memory, deterministic on and off, then TF32 on and
off for teacher G and KD G->S.

Not a training run: a fixed batch of 128 training images, 5 warm-up steps, 20 timed steps.
The KD teacher is an untrained TeacherG; step time does not depend on its weights.
"""

import time

import torch
from torch.utils.data import DataLoader

from equidistill import train as train_module  # sets CUBLAS_WORKSPACE_CONFIG first
from equidistill.data import train_dataset
from equidistill.losses import distillation_loss
from equidistill.models import TeacherG

BATCH_SIZE = 128
WARMUP_STEPS = 5
TIMED_STEPS = 20
DEVICE = train_module.DEVICE
RUNS = [
    ("student (CE)", "student", False),
    ("teacher_n (CE)", "teacher_n", False),
    ("teacher_g (CE)", "teacher_g", False),
    ("KD G->S", "student", True),
]
TF32_RUNS = [run for run in RUNS if run[0] in ("teacher_g (CE)", "KD G->S")]


def set_tf32(enabled):
    precision = "tf32" if enabled else "ieee"
    torch.backends.cudnn.conv.fp32_precision = precision
    torch.backends.cuda.matmul.fp32_precision = precision


def fixed_batch():
    torch.manual_seed(0)
    images, labels = next(iter(DataLoader(train_dataset(), batch_size=BATCH_SIZE)))
    return images.to(DEVICE), labels.to(DEVICE)


def frozen_teacher_g():
    teacher = TeacherG().to(DEVICE).eval()
    teacher.requires_grad_(False)
    return teacher


def make_step(model, teacher, images, labels):
    optimiser = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)

    def step():
        optimiser.zero_grad(set_to_none=True)
        logits = model(images)
        if teacher is None:
            loss = torch.nn.functional.cross_entropy(logits, labels)
        else:
            with torch.no_grad():
                teacher_logits = teacher(images)
            loss = distillation_loss(logits, teacher_logits, labels, 4.0, 0.9)
        loss.backward()
        optimiser.step()

    return step


def time_steps(step):
    for _ in range(WARMUP_STEPS):
        step()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(TIMED_STEPS):
        step()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / TIMED_STEPS * 1000


def probe(model_name, with_teacher, deterministic, images, labels):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    train_module.set_determinism(deterministic)
    model = train_module.MODEL_FACTORIES[model_name]().to(DEVICE).train()
    teacher = frozen_teacher_g() if with_teacher else None
    ms_per_step = time_steps(make_step(model, teacher, images, labels))
    return ms_per_step, torch.cuda.max_memory_allocated() / 2**20


def main():
    if DEVICE.type != "cuda":
        raise SystemExit("needs CUDA: the numbers are for the RTX 3050 Ti")
    images, labels = fixed_batch()
    print(f"{'run':<16}{'deterministic':>15}{'ms/step':>10}{'peak MB':>10}")
    for label, model_name, with_teacher in RUNS:
        for deterministic in (True, False):
            ms, peak = probe(model_name, with_teacher, deterministic, images, labels)
            print(f"{label:<16}{str(deterministic):>15}{ms:>10.1f}{peak:>10.1f}")

    print(f"\n{'run':<16}{'TF32':>6}{'deterministic':>15}{'ms/step':>10}{'peak MB':>10}")
    for label, model_name, with_teacher in TF32_RUNS:
        for tf32 in (True, False):
            set_tf32(tf32)
            for deterministic in (True, False):
                ms, peak = probe(model_name, with_teacher, deterministic, images, labels)
                print(f"{label:<16}{str(tf32):>6}{str(deterministic):>15}{ms:>10.1f}{peak:>10.1f}")


if __name__ == "__main__":
    main()
