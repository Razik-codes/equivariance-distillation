"""One JSON record per run, docs/protocol.md section 10."""

import json
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path

import escnn
import torch
import torchvision

from equidistill.data import REPO_ROOT
from equidistill.models import count_parameters
from equidistill.train import MODEL_FACTORIES

TRAINING_KEYS = (
    "train_loss",
    "val_accuracy",
    "epoch_seconds",
    "best_epoch",
    "best_val_accuracy",
    "peak_memory_mb",
    "checkpoint_path",
)


def _git(*args):
    completed = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    return completed.stdout.strip()


def git_state():
    """Commit hash, and whether tracked changes or untracked files differ from it."""
    return {"commit": _git("rev-parse", "HEAD"), "dirty": bool(_git("status", "--porcelain"))}


def library_versions():
    cuda_available = torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "escnn": escnn.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda_available else None,
        "gpu": torch.cuda.get_device_name() if cuda_available else None,
        "cudnn_conv_fp32_precision": torch.backends.cudnn.conv.fp32_precision,
        "cuda_matmul_fp32_precision": torch.backends.cuda.matmul.fp32_precision,
    }


def run_record(arm, config, train_result, eval_result, wall_seconds):
    return {
        "arm": arm,
        "seed": config.seed,
        "config": asdict(config),
        "git": git_state(),
        "versions": library_versions(),
        "parameter_count": count_parameters(MODEL_FACTORIES[config.model]()),
        "training": {key: train_result[key] for key in TRAINING_KEYS},
        "evaluation": eval_result,
        "wall_seconds": wall_seconds,
    }


def write_run_result(record, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))
