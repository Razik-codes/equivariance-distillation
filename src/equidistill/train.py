"""Training for teachers and student arms, docs/protocol.md sections 4-6.

Import this module before any CUDA work: it sets CUBLAS_WORKSPACE_CONFIG, which cuBLAS
reads only when its first handle is created.
"""

import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from equidistill import data
from equidistill.losses import distillation_loss
from equidistill.models import MODEL_NAMES, build

_CUDA_INITIALISED_BEFORE_CUBLAS_CONFIG = (
    torch.cuda.is_initialized() and "CUBLAS_WORKSPACE_CONFIG" not in os.environ
)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

DETERMINISTIC_CUBLAS_CONFIGS = (":4096:8", ":16:8")
FP32_PRECISION = "ieee"
CHECKPOINT_DIR = data.REPO_ROOT / "checkpoints"
KD_TEMPERATURE = 4.0
KD_ALPHA = 0.9
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class TrainConfig:
    model: str
    seed: int
    width: float = 1.0
    lr: float = 0.05
    clip: float | None = None
    epochs: int = 15
    batch_size: int = 128
    momentum: float = 0.9
    weight_decay: float = 5e-4
    train_angle_range: tuple[float, float] = data.ANGLE_RANGE
    teacher_checkpoint: str | None = None
    temperature: float | None = None
    alpha: float | None = None
    deterministic: bool = True
    num_workers: int = 2
    checkpoint_dir: str = str(CHECKPOINT_DIR)
    run_name: str | None = None

    def __post_init__(self):
        if self.model not in MODEL_NAMES:
            raise ValueError(f"unknown model {self.model!r}; choose from {list(MODEL_NAMES)}")
        if self.width != 1.0 and self.model != "teacher_n":
            raise ValueError("only teacher_n has a width")
        kd_fields = (self.teacher_checkpoint, self.temperature, self.alpha)
        if any(f is not None for f in kd_fields) and any(f is None for f in kd_fields):
            raise ValueError("KD needs teacher_checkpoint, temperature and alpha together")
        if self.num_workers < 1:
            raise ValueError(
                "num_workers must be >= 1 so training angles come from the loader seed, "
                "not from the global RNG shared with the model"
            )

    @property
    def is_kd(self):
        return self.teacher_checkpoint is not None

    @property
    def checkpoint_path(self):
        return Path(self.checkpoint_dir) / f"{self.run_name or default_run_name(self)}.pt"


def default_run_name(config):
    parts = [config.model]
    if config.model == "teacher_n":
        parts.append(f"w{config.width:g}")
    parts += [f"seed{config.seed}", f"lr{config.lr}", f"clip{config.clip}"]
    if config.train_angle_range != data.ANGLE_RANGE:
        parts.append(f"angles{config.train_angle_range[1]:g}")
    if config.is_kd:
        teacher_name = Path(config.teacher_checkpoint).stem
        parts += [f"kd-{teacher_name}", f"T{config.temperature}", f"alpha{config.alpha}"]
    return "_".join(parts)


def check_cublas_config():
    if _CUDA_INITIALISED_BEFORE_CUBLAS_CONFIG:
        raise RuntimeError(
            "CUDA was initialised before CUBLAS_WORKSPACE_CONFIG was set, so cuBLAS may not "
            "be deterministic. Import equidistill.train before any CUDA work, or export "
            "CUBLAS_WORKSPACE_CONFIG=:4096:8 in the shell."
        )
    value = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if value not in DETERMINISTIC_CUBLAS_CONFIGS:
        raise RuntimeError(
            f"CUBLAS_WORKSPACE_CONFIG={value!r}; deterministic mode needs one of "
            f"{DETERMINISTIC_CUBLAS_CONFIGS}"
        )


def set_determinism(enabled):
    if enabled:
        check_cublas_config()
    torch.use_deterministic_algorithms(enabled)
    torch.backends.cudnn.benchmark = False


def set_numerics():
    torch.backends.cudnn.conv.fp32_precision = FP32_PRECISION
    torch.backends.cuda.matmul.fp32_precision = FP32_PRECISION


def build_model(config):
    torch.manual_seed(config.seed)
    return build(config.model, config.width)


def save_checkpoint(path, model, config, epoch, val_accuracy):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": config.model,
            "width": config.width,
            "state_dict": model.state_dict(),
            "config": asdict(config),
            "epoch": epoch,
            "val_accuracy": val_accuracy,
        },
        path,
    )


def load_checkpoint(path, device=DEVICE):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build(checkpoint["model"], checkpoint["width"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device), checkpoint


def load_frozen_teacher(path, device=DEVICE):
    """The teacher in eval mode without gradients, and its calibration temperature tau."""
    teacher, checkpoint = load_checkpoint(path, device)
    if "calibration" not in checkpoint:
        raise ValueError(f"{path} has no calibration; run calibration.calibrate_teacher first")
    teacher.eval()
    teacher.requires_grad_(False)
    return teacher, checkpoint["calibration"]["tau"]


def make_loss_fn(config, teacher, teacher_tau):
    if teacher is None:
        return lambda logits, images, labels: F.cross_entropy(logits, labels)

    def kd_loss(logits, images, labels):
        with torch.no_grad():
            teacher_logits = teacher(images)
        return distillation_loss(
            logits, teacher_logits, labels, config.temperature, config.alpha,
            teacher_tau=teacher_tau,
        )

    return kd_loss


def train_one_epoch(model, loader, optimiser, loss_fn, clip):
    model.train()
    loss_sum = torch.zeros((), device=DEVICE)
    n_examples = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimiser.zero_grad(set_to_none=True)
        loss = loss_fn(model(images), images, labels)
        loss.backward()
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimiser.step()
        loss_sum += loss.detach() * len(labels)
        n_examples += len(labels)
    return (loss_sum / n_examples).item()


@torch.no_grad()
def evaluate_accuracy(model, loader):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=DEVICE)
    n_examples = 0
    for images, labels in loader:
        predictions = model(images.to(DEVICE)).argmax(dim=1)
        correct += (predictions == labels.to(DEVICE)).sum()
        n_examples += len(labels)
    return correct.item() / n_examples


def peak_memory_mb():
    if DEVICE.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated() / 2**20


def train(config, train_set=None, val_set=None):
    """Train ``config.model`` with CE, or with KD when a teacher checkpoint is given.

    Saves the best-validation-accuracy checkpoint to ``config.checkpoint_path`` and
    returns per-epoch train loss, val accuracy and wall time.
    """
    with data.training_in_progress():
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        set_determinism(config.deterministic)
        set_numerics()

        model = build_model(config).to(DEVICE)
        teacher, teacher_tau = (
            load_frozen_teacher(config.teacher_checkpoint) if config.is_kd else (None, None)
        )
        loss_fn = make_loss_fn(config, teacher, teacher_tau)

        if train_set is None:
            train_set = data.train_dataset(config.train_angle_range)
        if val_set is None:
            val_set = data.val_dataset()
        train_loader = data.training_loader(
            train_set, config.batch_size, config.seed, config.num_workers
        )
        val_loader = DataLoader(
            val_set, batch_size=config.batch_size, num_workers=config.num_workers
        )

        optimiser = torch.optim.SGD(
            model.parameters(),
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=config.epochs, eta_min=0.0
        )

        history = {"train_loss": [], "val_accuracy": [], "epoch_seconds": []}
        best_val_accuracy, best_epoch = -1.0, None
        for epoch in range(1, config.epochs + 1):
            start = time.perf_counter()
            train_loss = train_one_epoch(model, train_loader, optimiser, loss_fn, config.clip)
            val_accuracy = evaluate_accuracy(model, val_loader)
            scheduler.step()
            history["epoch_seconds"].append(time.perf_counter() - start)
            history["train_loss"].append(train_loss)
            history["val_accuracy"].append(val_accuracy)

            if val_accuracy > best_val_accuracy:
                best_val_accuracy, best_epoch = val_accuracy, epoch
                save_checkpoint(config.checkpoint_path, model, config, epoch, val_accuracy)

        return {
            **history,
            "best_epoch": best_epoch,
            "best_val_accuracy": best_val_accuracy,
            "teacher_tau": teacher_tau,
            "checkpoint_path": str(config.checkpoint_path),
            "peak_memory_mb": peak_memory_mb(),
            "final_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
