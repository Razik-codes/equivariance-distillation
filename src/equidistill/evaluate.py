"""Test-set evaluation, docs/protocol.md section 7.

Runs only after training: the test set is read through ``data.load_mnist``, which raises
``LeakageError`` inside ``data.training_in_progress()``.

Consistency and invariance KL compare each rotated prediction with the unrotated one, so
they average over the 23 non-zero test angles: "exact" is {90, 180, 270}, "other" the 20
interpolated angles. Rotated accuracy also keeps its 0-degree value and the 24-angle mean.
Every metric is reported for all classes and with classes 6 and 9 removed.
"""

import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from equidistill import data
from equidistill.train import DEVICE, load_checkpoint, peak_memory_mb, set_numerics

EVAL_BATCH_SIZE = 250
REFERENCE_ANGLE = 0.0
EXCLUDED_CLASSES = (6, 9)


@torch.no_grad()
def collect_logits(model, dataset, batch_size=EVAL_BATCH_SIZE, num_workers=2):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    logits, labels = [], []
    for images, batch_labels in loader:
        logits.append(model(images.to(DEVICE)).float().cpu())
        labels.append(batch_labels)
    return torch.cat(logits), torch.cat(labels)


def per_sample_kl(reference_logits, rotated_logits):
    """KL(softmax(reference) || softmax(rotated)) for each row, in float64."""
    reference_log_probs = F.log_softmax(reference_logits.double(), dim=1)
    rotated_log_probs = F.log_softmax(rotated_logits.double(), dim=1)
    return (reference_log_probs.exp() * (reference_log_probs - rotated_log_probs)).sum(dim=1)


def angle_groups(angles):
    rotated = [angle for angle in angles if angle != REFERENCE_ANGLE]
    return {
        "exact": [angle for angle in rotated if angle % 90 == 0],
        "other": [angle for angle in rotated if angle % 90 != 0],
    }


def fraction(matches):
    return matches.double().mean().item()


def mean_over(per_angle, angles):
    if not angles:
        return None
    return sum(per_angle[angle] for angle in angles) / len(angles)


def summarise(per_angle, groups):
    return {
        "per_angle": per_angle,
        "mean": mean_over(per_angle, groups["exact"] + groups["other"]),
        "exact": mean_over(per_angle, groups["exact"]),
        "other": mean_over(per_angle, groups["other"]),
    }


def rotation_metrics(logits_by_angle, labels, keep):
    """Rotated accuracy, consistency and invariance KL over the samples where ``keep``."""
    reference_logits = logits_by_angle[REFERENCE_ANGLE][keep]
    reference_predictions = reference_logits.argmax(dim=1)
    labels = labels[keep]

    accuracy, consistency, kl = {}, {}, {}
    for angle, logits in logits_by_angle.items():
        logits = logits[keep]
        predictions = logits.argmax(dim=1)
        accuracy[angle] = fraction(predictions == labels)
        if angle != REFERENCE_ANGLE:
            consistency[angle] = fraction(predictions == reference_predictions)
            kl[angle] = per_sample_kl(reference_logits, logits).mean().item()

    groups = angle_groups(list(logits_by_angle))
    return {
        "rotated_accuracy": {
            **summarise(accuracy, groups),
            "mean": mean_over(accuracy, list(accuracy)),
            "at_0": accuracy[REFERENCE_ANGLE],
        },
        "consistency": summarise(consistency, groups),
        "invariance_kl": summarise(kl, groups),
    }


def class_subsets(labels):
    return {
        "all_classes": torch.ones_like(labels, dtype=torch.bool),
        "without_6_9": ~torch.isin(labels, torch.tensor(EXCLUDED_CLASSES)),
    }


def collect_rotated_logits(model, rotated_sets, num_workers):
    if REFERENCE_ANGLE not in rotated_sets:
        raise ValueError("rotated_sets needs the 0-degree reference")
    logits_by_angle, labels = {}, None
    for angle, dataset in rotated_sets.items():
        logits_by_angle[angle], angle_labels = collect_logits(
            model, dataset, num_workers=num_workers
        )
        if labels is not None and not torch.equal(labels, angle_labels):
            raise ValueError(f"the samples at {angle} degrees are not in the reference order")
        labels = angle_labels
    return logits_by_angle, labels


def evaluate_model(model, in_dist_set, rotated_sets, num_workers=2, tau=1.0):
    """Metrics of ``model`` on ``in_dist_set`` and on ``rotated_sets`` ({angle: dataset},
    same images in the same order at every angle), computed from logits / ``tau``."""
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()

    in_dist_logits, in_dist_labels = collect_logits(model, in_dist_set, num_workers=num_workers)
    logits_by_angle, labels = collect_rotated_logits(model, rotated_sets, num_workers)
    in_dist_logits = in_dist_logits / tau
    logits_by_angle = {angle: logits / tau for angle, logits in logits_by_angle.items()}

    in_dist_correct = in_dist_logits.argmax(dim=1) == in_dist_labels
    in_dist_subsets = class_subsets(in_dist_labels)
    metrics = {
        name: {
            "in_dist_accuracy": fraction(in_dist_correct[in_dist_subsets[name]]),
            **rotation_metrics(logits_by_angle, labels, keep),
        }
        for name, keep in class_subsets(labels).items()
    }
    return {
        "tau": tau,
        "metrics": metrics,
        "eval_seconds": time.perf_counter() - start,
        "eval_peak_memory_mb": peak_memory_mb(),
    }


def evaluate_checkpoint(checkpoint_path, num_workers=2, tau=1.0):
    """Evaluate a saved model on the official test set. Call only after training ends."""
    set_numerics()
    in_dist_set = data.in_distribution_test_dataset()
    rotated_sets = {theta: data.rotated_test_dataset(theta) for theta in data.TEST_ANGLES}
    model, _ = load_checkpoint(checkpoint_path, DEVICE)
    return evaluate_model(model, in_dist_set, rotated_sets, num_workers, tau)
