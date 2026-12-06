"""Teacher mechanism check, docs/protocol.md section 5.1.

For each validation image, theta_a and theta_b are drawn from U[-30, 30] (on-support), and a
second theta_b from U[-180, 180] (off-support), all from one generator seeded 4, in that order.
For each calibrated teacher f (logits / tau) it reports the mean over validation images of
KL(softmax f(R_theta_a x) || softmax f(R_theta_b x)) and the matching consistency, for all
classes and with classes 6 and 9 removed. Uses validation data only and selects nothing.
"""

import json
from pathlib import Path

import torch

from equidistill import data
from equidistill.evaluate import class_subsets, collect_logits, fraction, per_sample_kl
from equidistill.train import DEVICE, load_checkpoint, set_numerics

MECHANISM_ANGLE_SEED = 4


def mechanism_angles(n):
    generator = torch.Generator().manual_seed(MECHANISM_ANGLE_SEED)
    theta_a = data.uniform_angles(n, generator, data.ANGLE_RANGE)
    theta_b_on_support = data.uniform_angles(n, generator, data.ANGLE_RANGE)
    theta_b_off_support = data.uniform_angles(n, generator, data.FULL_ROTATION_RANGE)
    return {"a": theta_a, "on_support": theta_b_on_support, "off_support": theta_b_off_support}


def pair_metrics(logits_a, logits_b, labels):
    kl = per_sample_kl(logits_a, logits_b)
    same_prediction = logits_a.argmax(dim=1) == logits_b.argmax(dim=1)
    return {
        name: {"invariance_kl": kl[keep].mean().item(), "consistency": fraction(same_prediction[keep])}
        for name, keep in class_subsets(labels).items()
    }


def check_teacher(checkpoint_path, images, labels, angles, num_workers):
    model, checkpoint = load_checkpoint(checkpoint_path, DEVICE)
    tau = checkpoint["calibration"]["tau"]
    logits = {
        key: collect_logits(
            model, data.RotatedMNIST(images, labels, key_angles), num_workers=num_workers
        )[0] / tau
        for key, key_angles in angles.items()
    }
    return {
        "checkpoint_path": str(checkpoint_path),
        "model": checkpoint["model"],
        "width": checkpoint["width"],
        "seed": checkpoint["config"]["seed"],
        "tau": tau,
        "on_support": pair_metrics(logits["a"], logits["on_support"], labels),
        "off_support": pair_metrics(logits["a"], logits["off_support"], labels),
    }


def run_mechanism_check(teacher_checkpoints, path, num_workers=2):
    """Check every calibrated teacher in ``teacher_checkpoints`` ({name: checkpoint path})
    and write the results as JSON to ``path``."""
    with data.training_in_progress():
        set_numerics()
        images, labels = data.val_images()
        angles = mechanism_angles(len(images))
        teachers = {
            name: check_teacher(checkpoint_path, images, labels, angles, num_workers)
            for name, checkpoint_path in teacher_checkpoints.items()
        }
    result = {
        "angle_seed": MECHANISM_ANGLE_SEED,
        "on_support_range": data.ANGLE_RANGE,
        "off_support_range": data.FULL_ROTATION_RANGE,
        "teachers": teachers,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    return result
