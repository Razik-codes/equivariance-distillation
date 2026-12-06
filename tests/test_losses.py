import math

import pytest
import torch
import torch.nn.functional as F

from equidistill.losses import distillation_loss


@pytest.fixture
def example():
    generator = torch.Generator().manual_seed(0)
    student_logits = torch.randn(8, 10, generator=generator)
    teacher_logits = 3 * torch.randn(8, 10, generator=generator)
    labels = torch.randint(0, 10, (8,), generator=generator)
    return student_logits, teacher_logits, labels


@pytest.mark.parametrize("temperature", [1.0, 4.0])
def test_kd_term_vanishes_for_equal_logits(example, temperature):
    student_logits, _, labels = example
    loss = distillation_loss(
        student_logits, student_logits, labels, temperature, alpha=1.0, teacher_tau=1.0
    )
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_equal_logits_leave_only_the_weighted_ce(example):
    student_logits, _, labels = example
    loss = distillation_loss(student_logits, student_logits, labels, 4.0, 0.5, teacher_tau=1.0)
    expected = 0.5 * F.cross_entropy(student_logits, labels)
    assert torch.allclose(loss, expected, atol=1e-6)


def test_alpha_zero_is_plain_ce(example):
    student_logits, teacher_logits, labels = example
    loss = distillation_loss(student_logits, teacher_logits, labels, 4.0, 0.0, teacher_tau=1.0)
    assert torch.allclose(loss, F.cross_entropy(student_logits, labels))


def loss_before_calibration(student_logits, teacher_logits, labels, temperature, alpha):
    """The KD loss as it was before tau was added, kept as the reference."""
    student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
    teacher_log_probs = F.log_softmax(teacher_logits / temperature, dim=1)
    soft_term = F.kl_div(
        student_log_probs, teacher_log_probs, log_target=True, reduction="batchmean"
    )
    hard_term = F.cross_entropy(student_logits, labels)
    return alpha * temperature**2 * soft_term + (1 - alpha) * hard_term


def test_tau_one_leaves_the_kd_loss_unchanged(example):
    student_logits, teacher_logits, labels = example
    loss = distillation_loss(student_logits, teacher_logits, labels, 4.0, 0.9, teacher_tau=1.0)
    reference = loss_before_calibration(student_logits, teacher_logits, labels, 4.0, 0.9)
    assert torch.equal(loss, reference)


@pytest.mark.parametrize("tau", [0.5, 2.0])
def test_tau_divides_the_teacher_logits(example, tau):
    student_logits, teacher_logits, labels = example
    loss = distillation_loss(student_logits, teacher_logits, labels, 4.0, 0.9, teacher_tau=tau)
    scaled_by_hand = distillation_loss(
        student_logits, teacher_logits / tau, labels, 4.0, 0.9, teacher_tau=1.0
    )
    unscaled = distillation_loss(student_logits, teacher_logits, labels, 4.0, 0.9, teacher_tau=1.0)
    assert torch.allclose(loss, scaled_by_hand, rtol=1e-6)
    assert not torch.allclose(loss, unscaled, rtol=1e-3)


def test_tau_is_required(example):
    student_logits, teacher_logits, labels = example
    with pytest.raises(TypeError):
        distillation_loss(student_logits, teacher_logits, labels, 4.0, 0.9)


def softmax_by_hand(logits):
    exps = [math.exp(z) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]


def kl_by_hand(p, q):
    return sum(p_i * (math.log(p_i) - math.log(q_i)) for p_i, q_i in zip(p, q))


def loss_by_hand(
    student_logits, teacher_logits, labels, temperature, alpha, tau=1.0, reverse_kl=False
):
    batch_size = len(labels)
    kl_total, ce_total = 0.0, 0.0
    for z_s, z_t, y in zip(student_logits, teacher_logits, labels):
        p_s = softmax_by_hand([z / temperature for z in z_s])
        p_t = softmax_by_hand([z / tau / temperature for z in z_t])
        kl_total += kl_by_hand(p_s, p_t) if reverse_kl else kl_by_hand(p_t, p_s)
        ce_total += -math.log(softmax_by_hand(z_s)[y])
    kl_mean, ce_mean = kl_total / batch_size, ce_total / batch_size
    return alpha * temperature**2 * kl_mean + (1 - alpha) * ce_mean


@pytest.mark.parametrize("tau", [1.0, 1.7])
def test_matches_hand_written_formula(tau):
    student_logits = [[2.0, -1.0, 0.5], [0.1, 0.3, -2.0]]
    teacher_logits = [[3.0, 0.0, -1.0], [-1.0, 2.5, 0.2]]
    labels = [0, 2]
    temperature, alpha = 2.0, 0.7

    loss = distillation_loss(
        torch.tensor(student_logits, dtype=torch.float64),
        torch.tensor(teacher_logits, dtype=torch.float64),
        torch.tensor(labels),
        temperature,
        alpha,
        teacher_tau=tau,
    )
    expected = loss_by_hand(student_logits, teacher_logits, labels, temperature, alpha, tau)
    with_reversed_kl = loss_by_hand(
        student_logits, teacher_logits, labels, temperature, alpha, tau, reverse_kl=True
    )

    assert loss.item() == pytest.approx(expected, rel=1e-12)
    assert loss.item() != pytest.approx(with_reversed_kl, rel=1e-3)
