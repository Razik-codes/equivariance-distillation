import torch

from equidistill.mechanism import mechanism_angles, pair_metrics

N = 6000


def test_angles_are_reproducible_and_in_range():
    first, second = mechanism_angles(N), mechanism_angles(N)
    for key in first:
        assert torch.equal(first[key], second[key])
    for key, limit in (("a", 30), ("on_support", 30), ("off_support", 180)):
        assert first[key].abs().max() <= limit
    assert first["off_support"].abs().max() > 30


def test_the_three_angle_draws_differ():
    angles = mechanism_angles(N)
    assert not torch.equal(angles["a"], angles["on_support"])
    assert not torch.equal(angles["on_support"], angles["off_support"] / 6)


def test_identical_outputs_give_zero_kl_and_full_consistency():
    logits = torch.randn(100, 10, generator=torch.Generator().manual_seed(0))
    labels = torch.arange(100) % 10
    metrics = pair_metrics(logits, logits.clone(), labels)
    for subset in ("all_classes", "without_6_9"):
        assert metrics[subset]["invariance_kl"] == 0.0
        assert metrics[subset]["consistency"] == 1.0


def test_kl_direction_is_a_relative_to_b():
    logits_a = torch.tensor([[2.0, 0.0, -1.0]])
    logits_b = torch.tensor([[0.0, 1.0, 0.5]])
    labels = torch.tensor([0])
    p_a, p_b = logits_a.double().softmax(dim=1), logits_b.double().softmax(dim=1)
    expected = (p_a * (p_a.log() - p_b.log())).sum().item()
    assert abs(pair_metrics(logits_a, logits_b, labels)["all_classes"]["invariance_kl"] - expected) < 1e-12
