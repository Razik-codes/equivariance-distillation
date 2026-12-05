"""Knowledge-distillation loss from docs/protocol.md section 4."""

import torch.nn.functional as F


def distillation_loss(student_logits, teacher_logits, labels, temperature, alpha):
    """alpha * T^2 * KL(p_t^T || p_s^T) + (1 - alpha) * CE(y, softmax(z_s))."""
    student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
    teacher_log_probs = F.log_softmax(teacher_logits.detach() / temperature, dim=1)
    soft_term = F.kl_div(
        student_log_probs, teacher_log_probs, log_target=True, reduction="batchmean"
    )
    hard_term = F.cross_entropy(student_logits, labels)
    return alpha * temperature**2 * soft_term + (1 - alpha) * hard_term
