"""Smoke run, docs/protocol.md gate 9.5: seed 0, 1 epoch, both teachers and all arms.

Not evidence for any claim. Checkpoints go to checkpoints/smoke/ and results to
results/smoke/, which git ignores. KD uses placeholder T and alpha until the section 6
grid has run; the values are recorded in each JSON's config.
"""

import time

from equidistill import train as train_module  # noqa: F401  sets CUBLAS_WORKSPACE_CONFIG first
from equidistill import data
from equidistill.evaluate import evaluate_checkpoint
from equidistill.results import run_record, write_run_result
from equidistill.train import TrainConfig, train

SEED = 0
EPOCHS = 1
PLACEHOLDER_TEMPERATURE = 4.0
PLACEHOLDER_ALPHA = 0.9
CHECKPOINT_DIR = data.REPO_ROOT / "checkpoints" / "smoke"
RESULTS_DIR = data.REPO_ROOT / "results" / "smoke"


def smoke_config(model, **overrides):
    return TrainConfig(
        model=model, seed=SEED, epochs=EPOCHS, checkpoint_dir=str(CHECKPOINT_DIR), **overrides
    )


def kd_from(teacher_record):
    return dict(
        teacher_checkpoint=teacher_record["training"]["checkpoint_path"],
        temperature=PLACEHOLDER_TEMPERATURE,
        alpha=PLACEHOLDER_ALPHA,
    )


def run(arm, config):
    print(f"--- {arm}: {config.model}", flush=True)
    start = time.perf_counter()
    train_result = train(config)
    eval_result = evaluate_checkpoint(train_result["checkpoint_path"])
    record = run_record(arm, config, train_result, eval_result, time.perf_counter() - start)
    write_run_result(record, RESULTS_DIR / f"{arm}.json")
    return record


def format_mb(value):
    return "n/a" if value is None else f"{value:.0f}"


def print_summary(records):
    header = (
        f"{'arm':<10}{'params':>10}{'s/epoch':>9}{'eval s':>8}{'total s':>9}"
        f"{'train MB':>10}{'eval MB':>9}{'in-dist':>9}{'cons':>7}{'KL':>8}"
    )
    print(header)
    for record in records:
        training, evaluation = record["training"], record["evaluation"]
        metrics = evaluation["metrics"]["all_classes"]
        seconds_per_epoch = sum(training["epoch_seconds"]) / len(training["epoch_seconds"])
        print(
            f"{record['arm']:<10}{record['parameter_count']:>10}{seconds_per_epoch:>9.1f}"
            f"{evaluation['eval_seconds']:>8.1f}{record['wall_seconds']:>9.1f}"
            f"{format_mb(training['peak_memory_mb']):>10}"
            f"{format_mb(evaluation['eval_peak_memory_mb']):>9}"
            f"{metrics['in_dist_accuracy']:>9.4f}{metrics['consistency']['mean']:>7.3f}"
            f"{metrics['invariance_kl']['mean']:>8.3f}"
        )


def main():
    teacher_g = run("teacher_g", smoke_config("teacher_g"))
    teacher_n = run("teacher_n", smoke_config("teacher_n"))
    records = [
        teacher_g,
        teacher_n,
        run("A0", smoke_config("student")),
        run("A1", smoke_config("student", train_angle_range=data.FULL_ROTATION_RANGE)),
        run("A2", smoke_config("student", **kd_from(teacher_g))),
        run("A3", smoke_config("student", **kd_from(teacher_n))),
    ]
    print_summary(records)
    print(f"wrote {len(records)} JSON files to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
