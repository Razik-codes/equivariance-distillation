"""Teacher calibration, docs/protocol.md section 3.2.

One scalar temperature tau > 0 per teacher checkpoint, fitted on the validation set by
minimising cross-entropy of logits / tau. The fit optimises log tau, so tau stays positive.
The result is stored in the checkpoint under "calibration", where KD reads it.
"""

import torch
import torch.nn.functional as F

from equidistill import data
from equidistill.evaluate import collect_logits, evaluate_checkpoint
from equidistill.results import read_run_result, write_run_result
from equidistill.train import DEVICE, load_checkpoint, set_numerics


def cross_entropy_at(logits, labels, tau):
    return F.cross_entropy(logits.double() / tau, labels).item()


def fit_temperature(logits, labels):
    logits = logits.double()
    log_tau = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.LBFGS(
        [log_tau],
        lr=1.0,
        max_iter=200,
        tolerance_grad=1e-12,
        tolerance_change=1e-15,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimiser.zero_grad()
        loss = F.cross_entropy(logits / log_tau.exp(), labels)
        loss.backward()
        return loss

    optimiser.step(closure)
    return log_tau.exp().item()


def validation_logits(checkpoint_path, num_workers=2):
    with data.training_in_progress():
        set_numerics()
        model, _ = load_checkpoint(checkpoint_path, DEVICE)
        return collect_logits(model, data.val_dataset(), num_workers=num_workers)


def store_calibration(checkpoint_path, calibration):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint["calibration"] = calibration
    torch.save(checkpoint, checkpoint_path)


def calibrate_teacher(checkpoint_path, num_workers=2):
    """Fit tau on the validation set, store it in the checkpoint, and return
    tau, validation accuracy and validation cross-entropy before and after scaling."""
    logits, labels = validation_logits(checkpoint_path, num_workers)
    tau = fit_temperature(logits, labels)
    calibration = {
        "tau": tau,
        "val_accuracy": (logits.argmax(dim=1) == labels).double().mean().item(),
        "val_ce_before": cross_entropy_at(logits, labels, 1.0),
        "val_ce_after": cross_entropy_at(logits, labels, tau),
    }
    store_calibration(checkpoint_path, calibration)
    return calibration


def calibrate_run_result(result_path, num_workers=2):
    """Calibrate the teacher of a run result file and add ``calibration`` and the test
    evaluation of logits / tau (``evaluation_calibrated``) to that file. Skips a file that
    already has a calibration."""
    record = read_run_result(result_path)
    if "calibration" in record:
        return record
    checkpoint_path = record["training"]["checkpoint_path"]
    record["calibration"] = calibrate_teacher(checkpoint_path, num_workers)
    record["evaluation_calibrated"] = evaluate_checkpoint(
        checkpoint_path, num_workers, tau=record["calibration"]["tau"]
    )
    write_run_result(record, result_path)
    return record
