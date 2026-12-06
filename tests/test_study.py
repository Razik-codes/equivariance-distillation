"""Logic of scripts/run_study.py, without training."""

import importlib.util
import json

import pytest

from equidistill import data
from equidistill.results import REPO_ROOT, write_run_result


def load_run_study():
    spec = importlib.util.spec_from_file_location(
        "run_study", REPO_ROOT / "scripts" / "run_study.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_study = load_run_study()


def test_choose_width_picks_the_closest_accuracy():
    assert run_study.choose_width(0.990, {0.5: 0.970, 1.0: 0.985, 2.0: 0.999}) == 1.0


def test_choose_width_breaks_ties_by_listed_order():
    assert run_study.choose_width(0.990, {0.5: 0.980, 1.0: 1.000, 2.0: 0.980}) == 0.5


def test_dirty_tree_refuses_to_start():
    with pytest.raises(SystemExit, match="uncommitted changes"):
        run_study.require_clean_tree(" M src/equidistill/train.py")
    run_study.require_clean_tree("")


def test_existing_result_is_skipped(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        run_study, "train_and_evaluate", lambda arm, config: calls.append(arm) or {"arm": arm}
    )
    config = run_study.study_config("student", 0)

    run_study.run_once("A0_seed0", "A0", config, tmp_path)
    run_study.run_once("A0_seed0", "A0", config, tmp_path)

    assert calls == ["A0"]
    assert json.loads((tmp_path / "A0_seed0.json").read_text()) == {"arm": "A0"}


def write_accuracy(results_dir, name, accuracy):
    write_run_result({"training": {"best_val_accuracy": accuracy}}, results_dir / f"{name}.json")


def test_width_choice_is_written_and_then_reused(tmp_path):
    write_accuracy(tmp_path, "teacher_g_seed0", 0.990)
    for width, accuracy in ((0.5, 0.980), (1.0, 0.988), (2.0, 0.995)):
        write_accuracy(tmp_path, run_study.teacher_n_name(width, 0), accuracy)

    assert run_study.teacher_n_width(tmp_path) == 1.0
    choice = json.loads((tmp_path / "teacher_n_choice.json").read_text())
    assert choice["chosen_width"] == 1.0
    assert choice["teacher_g_best_val_accuracy"] == 0.990
    assert [c["width"] for c in choice["candidates"]] == [0.5, 1.0, 2.0]

    write_accuracy(tmp_path, run_study.teacher_n_name(2.0, 0), 0.990)
    assert run_study.teacher_n_width(tmp_path) == 1.0


def test_study_uses_the_protocol_hyperparameters():
    config = run_study.study_config("student", 3)
    assert (config.lr, config.clip, config.epochs, config.batch_size) == (0.05, None, 15, 128)
    assert (config.momentum, config.weight_decay) == (0.9, 5e-4)
    assert (run_study.KD_TEMPERATURE, run_study.KD_ALPHA) == (4.0, 0.9)


def test_arms_match_the_protocol_table():
    assert run_study.ARMS == {
        "A0": (None, data.ANGLE_RANGE),
        "A1": (None, data.FULL_ROTATION_RANGE),
        "A2": ("teacher_g", data.ANGLE_RANGE),
        "A3": ("teacher_n", data.ANGLE_RANGE),
        "A4": ("teacher_g", data.FULL_ROTATION_RANGE),
        "A5": ("teacher_n", data.FULL_ROTATION_RANGE),
    }
    assert data.FULL_ROTATION_RANGE == (-180.0, 180.0) and data.ANGLE_RANGE == (-30.0, 30.0)


def test_all_twelve_teachers_are_calibrated():
    names = run_study.all_teacher_names(2.0)
    assert len(names) == len(set(names)) == 12
    assert "teacher_n_w2_seed4" in names and "teacher_n_w0.5_seed0" in names
