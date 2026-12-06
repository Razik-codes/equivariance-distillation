"""Per-run results record."""

import json
import re

import torch

from equidistill import results
from equidistill.models import build, count_parameters
from equidistill.results import git_state, library_versions, run_record, write_run_result
from equidistill.train import TrainConfig

TRAIN_RESULT = {
    "train_loss": [0.5],
    "val_accuracy": [0.9],
    "epoch_seconds": [12.0],
    "best_epoch": 1,
    "best_val_accuracy": 0.9,
    "teacher_tau": None,
    "peak_memory_mb": 100.0,
    "checkpoint_path": "checkpoints/x.pt",
    "final_state_dict": {"weight": torch.zeros(2)},
}
EVAL_RESULT = {"metrics": {"all_classes": {"in_dist_accuracy": 0.9}}, "eval_seconds": 3.0}


def test_git_state_has_commit_and_dirty_flag():
    state = git_state()
    assert re.fullmatch(r"[0-9a-f]{40}", state["commit"])
    assert isinstance(state["dirty"], bool)


def test_library_versions_are_recorded():
    versions = library_versions()
    for key in (
        "python",
        "torch",
        "torchvision",
        "escnn",
        "cuda",
        "cudnn_conv_fp32_precision",
        "cuda_matmul_fp32_precision",
    ):
        assert key in versions
    assert versions["python"] and versions["torch"] and versions["escnn"]


def test_record_round_trips_through_json_without_weights(tmp_path):
    config = TrainConfig(model="student", seed=3)
    record = run_record("A0", config, TRAIN_RESULT, EVAL_RESULT, wall_seconds=20.0)
    path = tmp_path / "nested" / "A0.json"
    write_run_result(record, path)

    loaded = json.loads(path.read_text())
    assert "final_state_dict" not in loaded["training"]
    assert loaded["seed"] == 3
    assert loaded["config"]["model"] == "student"
    assert loaded["parameter_count"] > 0
    assert loaded["evaluation"] == EVAL_RESULT
    assert loaded["wall_seconds"] == 20.0


def test_record_counts_parameters_of_the_configured_width():
    config = TrainConfig(model="teacher_n", seed=0, width=2.0)
    record = run_record("teacher_n", config, TRAIN_RESULT, EVAL_RESULT, wall_seconds=1.0)
    assert record["parameter_count"] == count_parameters(build("teacher_n", 2.0))
    assert record["parameter_count"] != count_parameters(build("student"))


def test_files_in_results_raw_do_not_make_the_tree_dirty():
    probe = results.RAW_RESULTS_DIR / "_dirty_check_probe.json"
    before = results.uncommitted_changes()
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text("{}")
    try:
        assert results.uncommitted_changes() == before
    finally:
        probe.unlink()
