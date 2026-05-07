import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """
    二分类知识蒸馏:硬标签 BCE + 温度缩放的 Bernoulli KL

    L_total = α · BCE(σ(z_s), y_hard)
            + (1-α) · T² · KL(P_t(T) || P_s(T))

    其中 P(T) = softmax([0, z/T]),等价于 Bernoulli(sigmoid(z/T))。
    原实现用 [-z/T, z/T] 会让有效温度减半并破坏 T² 的补偿关系。
    """

    def __init__(self, alpha: float = 0.3, temperature: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(
        self,
        student_logits: torch.Tensor,
        hard_labels: torch.Tensor,
        soft_labels: torch.Tensor,
    ) -> dict:
        bce = self.bce_loss(student_logits, hard_labels)

        soft_clipped = soft_labels.clamp(1e-7, 1 - 1e-7)
        teacher_logits = torch.log(soft_clipped / (1 - soft_clipped))

        T = self.temperature
        zero_s = torch.zeros_like(student_logits)
        zero_t = torch.zeros_like(teacher_logits)

        student_log_probs = F.log_softmax(
            torch.stack([zero_s, student_logits / T], dim=-1), dim=-1
        )
        teacher_probs = F.softmax(
            torch.stack([zero_t, teacher_logits / T], dim=-1), dim=-1
        )

        kl = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
        kl_scaled = kl * (T ** 2)

        total_loss = self.alpha * bce + (1 - self.alpha) * kl_scaled

        return {
            "loss": total_loss,
            "bce_loss": bce.detach(),
            "kl_loss": kl_scaled.detach(),
        }
