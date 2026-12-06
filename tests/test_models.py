import pytest
import torch

from equidistill.data import bilinear_rotate, load_mnist, normalise
from equidistill.models import TeacherG, build, count_parameters
from equidistill.train import DEVICE

BATCH_SIZE = 8
ROT90_TOLERANCE = 1e-4
MIRROR_TO_ROT90_RATIO = 100
MIRROR_TO_LOGIT_SCALE = 1e-3


def mirror(x):
    return torch.flip(x, dims=(-1,))


def rot90(x, k):
    return torch.rot90(x, k, dims=(-2, -1))


def max_logit_error(model, x, x_transformed):
    return (model(x) - model(x_transformed)).abs().max().item()


def logit_scale(model, x):
    return model(x).abs().max().item()


def rotated_45_error(model, raw):
    return max_logit_error(model, normalise(raw), normalise(bilinear_rotate(raw, 45.0)))


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return TeacherG().to(DEVICE).eval()


@pytest.fixture(scope="module")
def noise_raw():
    generator = torch.Generator().manual_seed(0)
    return torch.rand(BATCH_SIZE, 1, 28, 28, generator=generator).to(DEVICE)


@pytest.fixture(scope="module")
def noise(noise_raw):
    return normalise(noise_raw)


@pytest.fixture(scope="module")
def mnist_raw():
    images, _ = load_mnist(train=False)
    return (images[:BATCH_SIZE].unsqueeze(1).float() / 255.0).to(DEVICE)


@torch.no_grad()
def test_output_shape(model, noise):
    assert model(noise).shape == (BATCH_SIZE, 10)


@torch.no_grad()
@pytest.mark.parametrize("k", [1, 2, 3])
def test_rot90_invariance(model, noise, k):
    error = max_logit_error(model, noise, rot90(noise, k))
    print(f"\nrot90 k={k}: max logit error {error:.3e}")
    assert error < ROT90_TOLERANCE


@torch.no_grad()
def test_mirror_is_not_invariant(model, noise):
    max_rot90_error = max(max_logit_error(model, noise, rot90(noise, k)) for k in (1, 2, 3))
    scale = logit_scale(model, noise)
    rot90_bound = MIRROR_TO_ROT90_RATIO * max_rot90_error
    scale_bound = MIRROR_TO_LOGIT_SCALE * scale
    bound = max(rot90_bound, scale_bound)
    mirror_error = max_logit_error(model, noise, mirror(noise))
    print(
        f"\nmirror error {mirror_error:.3e} vs bound {bound:.3e} "
        f"(100 x max rot90 error = {rot90_bound:.3e}, "
        f"1e-3 x max|logits| = {scale_bound:.3e}, max|logits| = {scale:.3e})"
    )
    assert mirror_error >= bound


@torch.no_grad()
def test_report_45_degree_and_mirror_errors(model, noise_raw, mnist_raw):
    print(f"\nTeacherG parameters: {count_parameters(model)}")
    print(f"{'input':<8}{'45 deg err':>14}{'mirror err':>14}{'max|logits|':>14}")
    for name, raw in (("noise", noise_raw), ("MNIST", mnist_raw)):
        x = normalise(raw)
        print(
            f"{name:<8}"
            f"{rotated_45_error(model, raw):>14.3e}"
            f"{max_logit_error(model, x, mirror(x)):>14.3e}"
            f"{logit_scale(model, x):>14.3e}"
        )


def conv_widths(model):
    return tuple(m.out_channels for m in model.modules() if isinstance(m, torch.nn.Conv2d))


@pytest.mark.parametrize(
    "width, expected",
    [(0.5, (16, 32, 64, 128)), (1.0, (32, 64, 128, 256)), (2.0, (64, 128, 256, 512))],
)
def test_teacher_n_scales_every_student_width(width, expected):
    model = build("teacher_n", width)
    assert conv_widths(model) == expected
    assert model.classifier.in_features == expected[-1]


def test_teacher_n_at_width_one_is_the_student_architecture():
    assert count_parameters(build("teacher_n", 1.0)) == count_parameters(build("student"))


def test_only_teacher_n_takes_a_width():
    with pytest.raises(ValueError):
        build("student", 2.0)
