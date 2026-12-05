"""Evaluation metrics, checked against values worked out by hand."""

import math

import pytest
import torch
from torch.utils.data import Subset, TensorDataset

from equidistill import data
from equidistill.evaluate import (
    angle_groups,
    evaluate_checkpoint,
    evaluate_model,
    per_sample_kl,
)
from equidistill.models import TeacherG
from equidistill.train import DEVICE

NUM_CLASSES = 10
ANGLES = (0.0, 15.0, 90.0)
LABELS = torch.tensor([0, 1, 6])
# Predicted class of samples a, b, c at each angle (the table in FakeClassifier).
PREDICTED = {0.0: [0, 1, 9], 15.0: [1, 1, 6], 90.0: [0, 0, 9]}
# KL(L(i) || L(j)) for i != j, where L(k) has logit ln 2 at k and 0 elsewhere:
# 2/11 * ln(2) + 1/11 * ln(1/2).
KL_ONE_SWAP = math.log(2) / 11


def peaked_logits(predicted_class):
    logits = torch.zeros(NUM_CLASSES)
    logits[predicted_class] = math.log(2)
    return logits


class FakeClassifier(torch.nn.Module):
    """Looks up hand-chosen logits. Input i is a one-hot key for (angle, sample).

    sample  label   0 deg   15 deg   90 deg
    a       0       L(0)    L(1)     L(0)
    b       1       L(1)    L(1)     L(0)
    c       6       L(9)    L(6)     L(9)
    """

    def __init__(self):
        super().__init__()
        rows = [peaked_logits(c) for angle in ANGLES for c in PREDICTED[angle]]
        self.register_buffer("table", torch.stack(rows))

    def forward(self, one_hot_keys):
        return one_hot_keys @ self.table


def keyed_dataset(angle_index):
    keys = torch.arange(len(LABELS)) + angle_index * len(LABELS)
    one_hot = torch.nn.functional.one_hot(keys, len(ANGLES) * len(LABELS)).float()
    return TensorDataset(one_hot, LABELS)


@pytest.fixture(scope="module")
def fake_metrics():
    rotated_sets = {angle: keyed_dataset(i) for i, angle in enumerate(ANGLES)}
    in_dist_set = keyed_dataset(ANGLES.index(15.0))
    result = evaluate_model(FakeClassifier().to(DEVICE), in_dist_set, rotated_sets, num_workers=0)
    return result["metrics"]


def assert_summary(summary, per_angle, mean, exact, other):
    assert summary["per_angle"] == pytest.approx(per_angle)
    assert summary["mean"] == pytest.approx(mean)
    assert summary["exact"] == pytest.approx(exact)
    assert summary["other"] == pytest.approx(other)


def test_kl_of_one_swapped_peak():
    kl = per_sample_kl(peaked_logits(0).unsqueeze(0), peaked_logits(1).unsqueeze(0))
    assert kl.item() == pytest.approx(KL_ONE_SWAP)


def test_fake_classifier_all_classes(fake_metrics):
    metrics = fake_metrics["all_classes"]

    assert metrics["in_dist_accuracy"] == pytest.approx(2 / 3)

    accuracy = metrics["rotated_accuracy"]
    assert accuracy["per_angle"] == pytest.approx({0.0: 2 / 3, 15.0: 2 / 3, 90.0: 1 / 3})
    assert accuracy["mean"] == pytest.approx(5 / 9)
    assert accuracy["at_0"] == pytest.approx(2 / 3)
    assert accuracy["exact"] == pytest.approx(1 / 3)
    assert accuracy["other"] == pytest.approx(2 / 3)

    assert_summary(
        metrics["consistency"],
        per_angle={15.0: 1 / 3, 90.0: 2 / 3},
        mean=1 / 2,
        exact=2 / 3,
        other=1 / 3,
    )
    assert_summary(
        metrics["invariance_kl"],
        per_angle={15.0: 2 / 3 * KL_ONE_SWAP, 90.0: 1 / 3 * KL_ONE_SWAP},
        mean=1 / 2 * KL_ONE_SWAP,
        exact=1 / 3 * KL_ONE_SWAP,
        other=2 / 3 * KL_ONE_SWAP,
    )


def test_fake_classifier_without_6_and_9(fake_metrics):
    metrics = fake_metrics["without_6_9"]

    assert metrics["in_dist_accuracy"] == pytest.approx(1 / 2)

    accuracy = metrics["rotated_accuracy"]
    assert accuracy["per_angle"] == pytest.approx({0.0: 1.0, 15.0: 1 / 2, 90.0: 1 / 2})
    assert accuracy["mean"] == pytest.approx(2 / 3)
    assert accuracy["at_0"] == pytest.approx(1.0)

    assert_summary(
        metrics["consistency"],
        per_angle={15.0: 1 / 2, 90.0: 1 / 2},
        mean=1 / 2,
        exact=1 / 2,
        other=1 / 2,
    )
    assert_summary(
        metrics["invariance_kl"],
        per_angle={15.0: 1 / 2 * KL_ONE_SWAP, 90.0: 1 / 2 * KL_ONE_SWAP},
        mean=1 / 2 * KL_ONE_SWAP,
        exact=1 / 2 * KL_ONE_SWAP,
        other=1 / 2 * KL_ONE_SWAP,
    )


def test_unchanged_predictions_are_fully_consistent():
    same_set = keyed_dataset(0)
    rotated_sets = {angle: same_set for angle in ANGLES}
    result = evaluate_model(FakeClassifier().to(DEVICE), same_set, rotated_sets, num_workers=0)
    for metrics in result["metrics"].values():
        assert metrics["consistency"]["mean"] == 1.0
        assert metrics["invariance_kl"]["mean"] == pytest.approx(0.0, abs=1e-12)


def test_angle_groups_exclude_the_reference():
    groups = angle_groups(data.TEST_ANGLES)
    assert groups["exact"] == [90.0, 180.0, 270.0]
    assert len(groups["other"]) == 20
    assert 0.0 not in groups["other"]
    assert all(angle % 90 != 0 for angle in groups["other"])


def test_untrained_teacher_g_is_consistent_at_exact_angles():
    n_images = 64
    in_dist_set = Subset(data.in_distribution_test_dataset(), range(n_images))
    rotated_sets = {
        theta: Subset(data.rotated_test_dataset(theta), range(n_images))
        for theta in (0.0, 90.0, 180.0, 270.0)
    }
    torch.manual_seed(0)
    model = TeacherG().to(DEVICE)
    metrics = evaluate_model(model, in_dist_set, rotated_sets, num_workers=0)["metrics"]

    for subset in metrics.values():
        assert subset["consistency"]["exact"] == 1.0
        assert subset["invariance_kl"]["exact"] < 1e-6


def test_evaluation_refuses_to_run_during_training():
    with data.training_in_progress():
        with pytest.raises(data.LeakageError):
            evaluate_checkpoint("never-read.pt")
