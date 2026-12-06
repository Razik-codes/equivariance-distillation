"""The pilot study, docs/protocol.md section 11, steps 1-5, in order.

1. Teacher G, seeds 0-4.
2. Teacher N width screen, w in {0.5, 1, 2}, seed 0; the width rule of section 3.1 picks w
   and writes results/raw/teacher_n_choice.json.
3. Chosen teacher N, seeds 1-4 (seed 0 is the screen run).
4. Calibration (section 3.2) of every trained teacher, with a test evaluation of the
   calibrated logits, then the mechanism check (section 5.1) -> results/raw/mechanism.json.
5. Arms A0-A5, seeds 0-4; arm seed s distils from the teachers of seed s.

Every run writes one JSON to results/raw/ and is skipped when that file exists, so an
interrupted study resumes where it stopped. Refuses to start if anything outside
results/raw/ differs from the last commit (checked once, at start).
"""

import time

from equidistill import train as train_module  # noqa: F401  sets CUBLAS_WORKSPACE_CONFIG first
from equidistill import data
from equidistill.calibration import calibrate_run_result
from equidistill.evaluate import evaluate_checkpoint
from equidistill.mechanism import run_mechanism_check
from equidistill.results import (
    RAW_RESULTS_DIR,
    read_run_result,
    run_record,
    uncommitted_changes,
    write_run_result,
)
from equidistill.train import KD_ALPHA, KD_TEMPERATURE, TrainConfig, train

SEEDS = range(5)
SCREEN_SEED = 0
SCREEN_WIDTHS = (0.5, 1.0, 2.0)
LEARNING_RATE = 0.05
EPOCHS = 15
ARMS = {
    "A0": (None, data.ANGLE_RANGE),
    "A1": (None, data.FULL_ROTATION_RANGE),
    "A2": ("teacher_g", data.ANGLE_RANGE),
    "A3": ("teacher_n", data.ANGLE_RANGE),
    "A4": ("teacher_g", data.FULL_ROTATION_RANGE),
    "A5": ("teacher_n", data.FULL_ROTATION_RANGE),
}
CHOICE_NAME = "teacher_n_choice"
MECHANISM_NAME = "mechanism"


def require_clean_tree(changes=None):
    changes = uncommitted_changes() if changes is None else changes
    if changes:
        raise SystemExit(f"refusing to start: uncommitted changes outside results/raw/:\n{changes}")


def result_path(name, results_dir=RAW_RESULTS_DIR):
    return results_dir / f"{name}.json"


def teacher_g_name(seed):
    return f"teacher_g_seed{seed}"


def teacher_n_name(width, seed):
    return f"teacher_n_w{width:g}_seed{seed}"


def study_config(model, seed, **overrides):
    return TrainConfig(
        model=model, seed=seed, lr=LEARNING_RATE, clip=None, epochs=EPOCHS, **overrides
    )


def train_and_evaluate(arm, config):
    start = time.perf_counter()
    train_result = train(config)
    eval_result = evaluate_checkpoint(train_result["checkpoint_path"])
    return run_record(arm, config, train_result, eval_result, time.perf_counter() - start)


def run_once(name, arm, config, results_dir=RAW_RESULTS_DIR):
    path = result_path(name, results_dir)
    if path.exists():
        print(f"skip {name}: {path.name} exists", flush=True)
        return read_run_result(path)
    print(f"run  {name}", flush=True)
    record = train_and_evaluate(arm, config)
    write_run_result(record, path)
    return record


def best_val_accuracy(name, results_dir=RAW_RESULTS_DIR):
    return read_run_result(result_path(name, results_dir))["training"]["best_val_accuracy"]


def choose_width(teacher_g_accuracy, candidate_accuracies):
    """The width whose accuracy is closest to teacher G's; ties go to the first listed."""
    return min(
        candidate_accuracies, key=lambda width: abs(candidate_accuracies[width] - teacher_g_accuracy)
    )


def teacher_n_width(results_dir=RAW_RESULTS_DIR):
    path = result_path(CHOICE_NAME, results_dir)
    if path.exists():
        return read_run_result(path)["chosen_width"]
    teacher_g_accuracy = best_val_accuracy(teacher_g_name(SCREEN_SEED), results_dir)
    candidates = {
        width: best_val_accuracy(teacher_n_name(width, SCREEN_SEED), results_dir)
        for width in SCREEN_WIDTHS
    }
    chosen = choose_width(teacher_g_accuracy, candidates)
    write_run_result(
        {
            "rule": "width whose best validation accuracy (seed 0) is closest to teacher G's "
            "(seed 0); ties go to the smaller width",
            "seed": SCREEN_SEED,
            "teacher_g_best_val_accuracy": teacher_g_accuracy,
            "candidates": [
                {
                    "width": width,
                    "best_val_accuracy": accuracy,
                    "abs_difference": abs(accuracy - teacher_g_accuracy),
                }
                for width, accuracy in candidates.items()
            ],
            "chosen_width": chosen,
        },
        path,
    )
    return chosen


def train_teachers():
    for seed in SEEDS:
        run_once(teacher_g_name(seed), "teacher_g", study_config("teacher_g", seed))
    for width in SCREEN_WIDTHS:
        config = study_config("teacher_n", SCREEN_SEED, width=width)
        run_once(teacher_n_name(width, SCREEN_SEED), "teacher_n", config)
    width = teacher_n_width()
    print(f"teacher N width: {width:g}", flush=True)
    for seed in SEEDS:
        if seed != SCREEN_SEED:
            config = study_config("teacher_n", seed, width=width)
            run_once(teacher_n_name(width, seed), "teacher_n", config)
    return width


def all_teacher_names(width):
    return (
        [teacher_g_name(seed) for seed in SEEDS]
        + [teacher_n_name(screen_width, SCREEN_SEED) for screen_width in SCREEN_WIDTHS]
        + [teacher_n_name(width, seed) for seed in SEEDS if seed != SCREEN_SEED]
    )


def calibrate_teachers(width):
    names = all_teacher_names(width)
    checkpoints = {}
    for name in names:
        record = calibrate_run_result(result_path(name))
        print(f"tau  {name}: {record['calibration']['tau']:.4f}", flush=True)
        checkpoints[name] = record["training"]["checkpoint_path"]
    mechanism_path = result_path(MECHANISM_NAME)
    if mechanism_path.exists():
        print(f"skip mechanism check: {mechanism_path.name} exists", flush=True)
    else:
        run_mechanism_check(checkpoints, mechanism_path)


def teacher_checkpoint(teacher, seed, width):
    name = teacher_g_name(seed) if teacher == "teacher_g" else teacher_n_name(width, seed)
    return read_run_result(result_path(name))["training"]["checkpoint_path"]


def arm_config(arm, seed, width):
    teacher, angle_range = ARMS[arm]
    if teacher is None:
        return study_config("student", seed, train_angle_range=angle_range)
    return study_config(
        "student",
        seed,
        train_angle_range=angle_range,
        teacher_checkpoint=teacher_checkpoint(teacher, seed, width),
        temperature=KD_TEMPERATURE,
        alpha=KD_ALPHA,
    )


def train_students(width):
    for seed in SEEDS:
        for arm in ARMS:
            run_once(f"{arm}_seed{seed}", arm, arm_config(arm, seed, width))


def main():
    require_clean_tree()
    start = time.perf_counter()
    width = train_teachers()
    calibrate_teachers(width)
    train_students(width)
    print(f"done in {(time.perf_counter() - start) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
