"""Training function tests on small subsets of the real train/val split (no long runs)."""

import pytest
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from equidistill import data
from equidistill import train as train_module
from equidistill.calibration import store_calibration
from equidistill.models import build, count_parameters
from equidistill.train import (
    TrainConfig,
    build_model,
    evaluate_accuracy,
    load_checkpoint,
    train,
)

N_TRAIN = 256
N_VAL = 128
BATCH_SIZE = 64


@pytest.fixture(scope="module")
def small_sets():
    return (
        Subset(data.train_dataset(), range(N_TRAIN)),
        Subset(data.val_dataset(), range(N_VAL)),
    )


def small_config(tmp_path, **overrides):
    fields = dict(model="student", seed=0, epochs=2, batch_size=BATCH_SIZE)
    fields.update(overrides)
    return TrainConfig(checkpoint_dir=str(tmp_path), **fields)


def test_ce_run_records_each_epoch_and_keeps_the_best(tmp_path, small_sets):
    result = train(small_config(tmp_path), *small_sets)

    for key in ("train_loss", "val_accuracy", "epoch_seconds"):
        assert len(result[key]) == 2
    assert result["best_val_accuracy"] == max(result["val_accuracy"])
    assert result["val_accuracy"][result["best_epoch"] - 1] == result["best_val_accuracy"]

    model, checkpoint = load_checkpoint(result["checkpoint_path"])
    assert checkpoint["epoch"] == result["best_epoch"]
    val_loader = DataLoader(small_sets[1], batch_size=BATCH_SIZE)
    assert evaluate_accuracy(model, val_loader) == result["best_val_accuracy"]


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="determinism must be checked on CUDA, where the nondeterministic kernels are; "
    "no GPU available",
)
@pytest.mark.parametrize("model_name", ["student", "teacher_g"])
def test_identical_runs_are_bit_identical_on_cuda(tmp_path, small_sets, model_name):
    first = train(small_config(tmp_path / "a", model=model_name), *small_sets)
    second = train(small_config(tmp_path / "b", model=model_name), *small_sets)

    assert first["train_loss"] == second["train_loss"]
    assert first["final_state_dict"].keys() == second["final_state_dict"].keys()
    for name, tensor in first["final_state_dict"].items():
        assert torch.equal(tensor, second["final_state_dict"][name]), name


def test_determinism_refuses_cuda_initialised_before_cublas_config(monkeypatch):
    monkeypatch.setattr(train_module, "_CUDA_INITIALISED_BEFORE_CUBLAS_CONFIG", True)
    with pytest.raises(RuntimeError, match="before CUBLAS_WORKSPACE_CONFIG"):
        train_module.set_determinism(True)


def test_determinism_refuses_wrong_cublas_config(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":0:0")
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
        train_module.set_determinism(True)


def test_kd_teacher_stays_frozen_and_unchanged(tmp_path, small_sets, monkeypatch):
    teacher_config = small_config(tmp_path, model="teacher_n", epochs=1)
    teacher_path = train(teacher_config, *small_sets)["checkpoint_path"]
    store_calibration(teacher_path, {"tau": 1.5})
    saved_state = torch.load(teacher_path, weights_only=True)["state_dict"]

    loaded_teachers = []
    original_load_frozen_teacher = train_module.load_frozen_teacher

    def capture_teacher(path, device=train_module.DEVICE):
        teacher, tau = original_load_frozen_teacher(path, device)
        loaded_teachers.append(teacher)
        return teacher, tau

    monkeypatch.setattr(train_module, "load_frozen_teacher", capture_teacher)
    kd_config = small_config(
        tmp_path, epochs=1, teacher_checkpoint=teacher_path, temperature=4.0, alpha=0.9
    )
    result = train(kd_config, *small_sets)

    (teacher,) = loaded_teachers
    assert not teacher.training
    assert not any(p.requires_grad for p in teacher.parameters())
    for name, tensor in teacher.state_dict().items():
        assert torch.equal(tensor.cpu(), saved_state[name].cpu()), name
    assert len(result["train_loss"]) == 1
    assert result["teacher_tau"] == 1.5


def test_kd_refuses_an_uncalibrated_teacher(tmp_path, small_sets):
    teacher_config = small_config(tmp_path, model="teacher_n", epochs=1)
    teacher_path = train(teacher_config, *small_sets)["checkpoint_path"]
    kd_config = small_config(
        tmp_path, epochs=1, teacher_checkpoint=teacher_path, temperature=4.0, alpha=0.9
    )
    with pytest.raises(ValueError, match="no calibration"):
        train(kd_config, *small_sets)


def test_teacher_n_width_survives_save_and_load(tmp_path, small_sets):
    config = small_config(tmp_path, model="teacher_n", width=0.5, epochs=1)
    path = train(config, *small_sets)["checkpoint_path"]
    model, checkpoint = load_checkpoint(path)
    assert checkpoint["width"] == 0.5
    assert count_parameters(model) == count_parameters(build("teacher_n", 0.5))
    assert "w0.5" in config.checkpoint_path.name


def test_student_init_is_identical_across_arms():
    ce_model = build_model(TrainConfig(model="student", seed=3))
    kd_model = build_model(
        TrainConfig(
            model="student", seed=3, teacher_checkpoint="unused.pt", temperature=4.0, alpha=0.9
        )
    )
    for name, tensor in ce_model.state_dict().items():
        assert torch.equal(tensor, kd_model.state_dict()[name]), name


class PeeksAtTestSet(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, index):
        data.in_distribution_test_dataset()


def test_training_refuses_test_set_access(tmp_path, small_sets):
    with pytest.raises(data.LeakageError):
        train(small_config(tmp_path, epochs=1), small_sets[0], PeeksAtTestSet())
    data.load_mnist(train=False)


@pytest.mark.parametrize(
    "fields",
    [
        dict(teacher_checkpoint="t.pt"),
        dict(teacher_checkpoint="t.pt", temperature=4.0),
        dict(alpha=0.5),
        dict(num_workers=0),
        dict(width=2.0),
    ],
)
def test_invalid_config_is_rejected(fields):
    with pytest.raises(ValueError):
        TrainConfig(model="student", seed=0, **fields)


def test_a1_and_a0_do_not_share_a_checkpoint():
    a0 = TrainConfig(model="student", seed=0)
    a1 = TrainConfig(model="student", seed=0, train_angle_range=data.FULL_ROTATION_RANGE)
    assert a0.checkpoint_path != a1.checkpoint_path
