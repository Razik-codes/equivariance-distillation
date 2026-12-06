import pytest
import torch

from equidistill.calibration import calibrate_teacher, cross_entropy_at, fit_temperature
from equidistill.train import TrainConfig, build_model, load_frozen_teacher, save_checkpoint


def calibrated_logits(n, n_classes=10, seed=0):
    """Logits with labels drawn from softmax(logits), so tau = 1 is the true calibration."""
    generator = torch.Generator().manual_seed(seed)
    logits = 2.0 * torch.randn(n, n_classes, generator=generator, dtype=torch.float64)
    labels = torch.multinomial(logits.softmax(dim=1), 1, generator=generator).squeeze(1)
    return logits, labels


@pytest.mark.parametrize("true_tau", [0.5, 1.0, 3.0])
def test_fit_recovers_the_scaling_of_calibrated_logits(true_tau):
    logits, labels = calibrated_logits(50_000)
    tau = fit_temperature(logits * true_tau, labels)
    assert tau == pytest.approx(true_tau, rel=0.03)


def test_fit_never_raises_cross_entropy():
    logits, labels = calibrated_logits(5_000, seed=1)
    overconfident = 4.0 * logits
    tau = fit_temperature(overconfident, labels)
    assert cross_entropy_at(overconfident, labels, tau) <= cross_entropy_at(overconfident, labels, 1.0)
    assert torch.equal((overconfident / tau).argmax(dim=1), overconfident.argmax(dim=1))


def test_calibration_is_stored_with_the_teacher(tmp_path):
    config = TrainConfig(model="student", seed=0, checkpoint_dir=str(tmp_path))
    save_checkpoint(config.checkpoint_path, build_model(config), config, epoch=0, val_accuracy=0.0)

    calibration = calibrate_teacher(config.checkpoint_path)

    assert calibration["tau"] > 0
    assert calibration["val_ce_after"] <= calibration["val_ce_before"]
    _, stored_tau = load_frozen_teacher(config.checkpoint_path)
    assert stored_tau == calibration["tau"]
