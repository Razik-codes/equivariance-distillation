"""Smoke run, docs/protocol.md section 9: seed 0, 1 epoch, both teachers (teacher N at
width 1), their calibration, the mechanism check, and arms A0-A5.

Not evidence for any claim. Checkpoints go to checkpoints/smoke/ and results to
results/smoke/, which git ignores. Arms, T and alpha are the ones run_study.py uses.
"""

import time

from equidistill import train as train_module  # noqa: F401  sets CUBLAS_WORKSPACE_CONFIG first
from equidistill import data
from equidistill.calibration import calibrate_run_result
from equidistill.evaluate import evaluate_checkpoint
from equidistill.mechanism import run_mechanism_check
from equidistill.results import run_record, write_run_result
from equidistill.train import KD_ALPHA, KD_TEMPERATURE, TrainConfig, train
from run_study import ARMS

SEED = 0
EPOCHS = 1
CHECKPOINT_DIR = data.REPO_ROOT / "checkpoints" / "smoke"
RESULTS_DIR = data.REPO_ROOT / "results" / "smoke"


def smoke_config(model, **overrides):
    return TrainConfig(
        model=model, seed=SEED, epochs=EPOCHS, checkpoint_dir=str(CHECKPOINT_DIR), **overrides
    )


def arm_config(arm, teachers):
    teacher, angle_range = ARMS[arm]
    if teacher is None:
        return smoke_config("student", train_angle_range=angle_range)
    return smoke_config(
        "student",
        train_angle_range=angle_range,
        teacher_checkpoint=teachers[teacher]["training"]["checkpoint_path"],
        temperature=KD_TEMPERATURE,
        alpha=KD_ALPHA,
    )


def result_path(arm):
    return RESULTS_DIR / f"{arm}.json"


def run(arm, config):
    print(f"--- {arm}: {config.model}", flush=True)
    start = time.perf_counter()
    train_result = train(config)
    eval_result = evaluate_checkpoint(train_result["checkpoint_path"])
    record = run_record(arm, config, train_result, eval_result, time.perf_counter() - start)
    write_run_result(record, result_path(arm))
    return record


def format_optional(value, spec):
    return "-" if value is None else format(value, spec)


def format_range(angle_range):
    low, high = angle_range
    return f"[{low:g}, {high:g}]"


def tau_of(record):
    if "calibration" in record:
        return record["calibration"]["tau"]
    return record["training"]["teacher_tau"]


def print_config_table(records):
    print(
        f"{'arm':<10}{'model':<11}{'train angles':>14}{'val angles':>18}{'lr':>6}{'clip':>6}"
        f"{'epochs':>8}{'T':>5}{'alpha':>7}{'tau':>8}"
    )
    validation_angles = f"{format_range(data.ANGLE_RANGE)} s{data.VAL_ANGLE_SEED}"
    for record in records:
        config = record["config"]
        print(
            f"{record['arm']:<10}{config['model']:<11}"
            f"{format_range(config['train_angle_range']):>14}{validation_angles:>18}"
            f"{config['lr']:>6g}{format_optional(config['clip'], 'g'):>6}{config['epochs']:>8}"
            f"{format_optional(config['temperature'], 'g'):>5}"
            f"{format_optional(config['alpha'], 'g'):>7}"
            f"{format_optional(tau_of(record), '.4f'):>8}"
        )


def print_summary(records):
    print(
        f"{'arm':<10}{'params':>10}{'s/epoch':>9}{'eval s':>8}{'total s':>9}"
        f"{'train MB':>10}{'eval MB':>9}{'in-dist':>9}{'cons':>7}{'KL':>8}"
    )
    for record in records:
        training, evaluation = record["training"], record["evaluation"]
        metrics = evaluation["metrics"]["all_classes"]
        seconds_per_epoch = sum(training["epoch_seconds"]) / len(training["epoch_seconds"])
        print(
            f"{record['arm']:<10}{record['parameter_count']:>10}{seconds_per_epoch:>9.1f}"
            f"{evaluation['eval_seconds']:>8.1f}{record['wall_seconds']:>9.1f}"
            f"{format_optional(training['peak_memory_mb'], '.0f'):>10}"
            f"{format_optional(evaluation['eval_peak_memory_mb'], '.0f'):>9}"
            f"{metrics['in_dist_accuracy']:>9.4f}{metrics['consistency']['mean']:>7.3f}"
            f"{metrics['invariance_kl']['mean']:>8.3f}"
        )


def print_calibration(teachers):
    print(f"{'teacher':<10}{'tau':>8}{'val acc':>9}{'CE before':>11}{'CE after':>10}{'KL cal.':>9}")
    for name, record in teachers.items():
        calibration = record["calibration"]
        calibrated_kl = record["evaluation_calibrated"]["metrics"]["all_classes"]
        print(
            f"{name:<10}{calibration['tau']:>8.4f}{calibration['val_accuracy']:>9.4f}"
            f"{calibration['val_ce_before']:>11.4f}{calibration['val_ce_after']:>10.4f}"
            f"{calibrated_kl['invariance_kl']['mean']:>9.3f}"
        )


def print_mechanism(mechanism):
    print(f"{'teacher':<10}{'on KL':>8}{'on cons':>9}{'off KL':>8}{'off cons':>10}")
    for name, result in mechanism["teachers"].items():
        on, off = result["on_support"]["all_classes"], result["off_support"]["all_classes"]
        print(
            f"{name:<10}{on['invariance_kl']:>8.4f}{on['consistency']:>9.4f}"
            f"{off['invariance_kl']:>8.4f}{off['consistency']:>10.4f}"
        )


def main():
    teachers = {}
    for name in ("teacher_g", "teacher_n"):
        run(name, smoke_config(name))
        teachers[name] = calibrate_run_result(result_path(name))
    mechanism = run_mechanism_check(
        {name: record["training"]["checkpoint_path"] for name, record in teachers.items()},
        RESULTS_DIR / "mechanism.json",
    )
    students = [run(arm, arm_config(arm, teachers)) for arm in ARMS]
    records = [*teachers.values(), *students]

    print("\nConfigs")
    print_config_table(records)
    print("\nCosts and test metrics (raw logits)")
    print_summary(records)
    print("\nCalibration")
    print_calibration(teachers)
    print("\nMechanism check (calibrated teachers, validation set, all classes)")
    print_mechanism(mechanism)
    print(f"\nwrote {len(records)} run files and mechanism.json to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
