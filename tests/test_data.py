import pytest
import torch

from equidistill.data import (
    ANGLE_RANGE,
    IN_DIST_TEST_ANGLE_SEED,
    MNIST_MEAN,
    MNIST_STD,
    VAL_ANGLE_SEED,
    bilinear_rotate,
    fixed_angles,
    load_split,
    make_split,
    normalise,
    rotate,
    train_dataset,
    val_dataset,
)

ROT90_TOLERANCE = 1e-5


def off_centre_l_shape():
    image = torch.zeros(1, 28, 28)
    image[0, 4:16, 5:8] = 1.0
    image[0, 13:16, 5:14] = 1.0
    return image


@pytest.fixture(scope="module")
def split():
    return make_split()


def test_split_sizes(split):
    assert len(split["train"]) == 54000
    assert len(split["val"]) == 6000


def test_split_is_a_partition(split):
    train, val = set(split["train"]), set(split["val"])
    assert train.isdisjoint(val)
    assert train | val == set(range(60000))


def test_split_is_deterministic(split):
    assert make_split() == split


def test_saved_split_matches_seed_0(split):
    assert load_split() == split


def test_fixed_angles_are_reproducible_and_in_range():
    angles = fixed_angles(6000, VAL_ANGLE_SEED)
    assert torch.equal(angles, fixed_angles(6000, VAL_ANGLE_SEED))
    low, high = ANGLE_RANGE
    assert angles.min() >= low and angles.max() <= high


def test_val_and_test_angles_differ():
    assert not torch.equal(
        fixed_angles(6000, VAL_ANGLE_SEED), fixed_angles(6000, IN_DIST_TEST_ANGLE_SEED)
    )


def test_fixed_angles_leave_global_rng_untouched():
    state_before = torch.get_rng_state()
    fixed_angles(6000, VAL_ANGLE_SEED)
    assert torch.equal(torch.get_rng_state(), state_before)


def test_val_item_is_the_same_on_every_access():
    dataset = val_dataset()
    first, _ = dataset[0]
    torch.manual_seed(123)
    second, _ = dataset[0]
    assert torch.equal(first, second)


def test_train_angles_are_fresh_but_seeded():
    dataset = train_dataset()
    torch.manual_seed(0)
    first, _ = dataset[0]
    second, _ = dataset[0]
    assert not torch.equal(first, second)
    torch.manual_seed(0)
    repeated, _ = dataset[0]
    assert torch.equal(first, repeated)


def test_l_shape_rotations_are_all_distinct():
    image = off_centre_l_shape()
    rotations = [torch.rot90(image, k, dims=(-2, -1)) for k in range(4)]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not torch.equal(rotations[i], rotations[j])


@pytest.mark.parametrize("angle", [90.0, -90.0, 180.0])
def test_bilinear_matches_rot90(angle):
    image = off_centre_l_shape()
    exact = torch.rot90(image, int(angle // 90), dims=(-2, -1))
    difference = (bilinear_rotate(image, angle) - exact).abs().max().item()
    assert difference < ROT90_TOLERANCE, f"max abs diff {difference:.3e} at {angle} degrees"


def test_bilinear_90_is_not_clockwise():
    image = off_centre_l_shape()
    clockwise = torch.rot90(image, -1, dims=(-2, -1))
    assert (bilinear_rotate(image, 90.0) - clockwise).abs().max().item() > 0.5


def test_rotate_dispatches_quarter_turns_to_rot90():
    image = off_centre_l_shape()
    assert torch.equal(rotate(image, 90.0), torch.rot90(image, 1, dims=(-2, -1)))
    assert torch.equal(rotate(image, -90.0), torch.rot90(image, -1, dims=(-2, -1)))


def test_rotate_zero_is_identity():
    image = off_centre_l_shape()
    assert torch.equal(rotate(image, 0.0), image)


def test_corners_are_black_after_rotate_then_normalise():
    image = normalise(rotate(off_centre_l_shape(), 45.0))
    black = (0.0 - MNIST_MEAN) / MNIST_STD
    corners = image[0, [0, 0, -1, -1], [0, -1, 0, -1]]
    assert torch.allclose(corners, torch.full_like(corners, black))
