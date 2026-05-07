import math

import pytest
import torch

from src.models.loss import DistillationLoss


def _make_loss(alpha=0.5, T=2.0):
    return DistillationLoss(alpha=alpha, temperature=T)


def test_kl_zero_when_teacher_matches_student():
    """teacher_prob=student_prob 时 KL 应该恰好为 0。"""
    loss_fn = _make_loss()
    # student_logit=0 <=> sigmoid=0.5,和 soft_label=0.5 完全一致
    z = torch.zeros(8)
    hard = torch.zeros(8)
    soft = torch.full((8,), 0.5)
    out = loss_fn(z, hard, soft)
    assert out["kl_loss"].item() == pytest.approx(0.0, abs=1e-6)


def test_kl_positive_when_disagreeing():
    """方向相反时 KL 要显著大于相同方向时。"""
    loss_fn = _make_loss()

    z_agree = torch.full((4,), 5.0)
    z_disagree = torch.full((4,), -5.0)
    hard = torch.ones(4)
    soft = torch.full((4,), 0.99)

    kl_agree = loss_fn(z_agree, hard, soft)["kl_loss"].item()
    kl_disagree = loss_fn(z_disagree, hard, soft)["kl_loss"].item()
    assert kl_disagree > kl_agree + 1.0, (
        f"KL should blow up when directions disagree, "
        f"got agree={kl_agree:.4f}, disagree={kl_disagree:.4f}"
    )


def test_loss_dict_contract():
    """loss forward 必须返回包含 loss/bce_loss/kl_loss 的 dict,且都是有限标量。"""
    loss_fn = _make_loss()
    z = torch.randn(16)
    hard = torch.randint(0, 2, (16,)).float()
    soft = torch.rand(16)
    out = loss_fn(z, hard, soft)
    assert set(out.keys()) == {"loss", "bce_loss", "kl_loss"}
    for k, v in out.items():
        assert torch.isfinite(v).all(), f"{k} is not finite: {v}"
        assert v.dim() == 0, f"{k} should be scalar, got shape {v.shape}"


def test_total_loss_respects_alpha():
    """alpha=1.0 => 全 BCE;alpha=0.0 => 全 KL。"""
    z = torch.zeros(4, requires_grad=True)
    hard = torch.ones(4)
    soft = torch.full((4,), 0.5)

    out_alpha1 = _make_loss(alpha=1.0)(z, hard, soft)
    out_alpha0 = _make_loss(alpha=0.0)(z, hard, soft)

    # alpha=1.0 => loss == bce_loss
    assert out_alpha1["loss"].item() == pytest.approx(out_alpha1["bce_loss"].item())
    # alpha=0.0 => loss == kl_loss,且由于 teacher=0.5=student => kl=0 => loss=0
    assert out_alpha0["loss"].item() == pytest.approx(0.0, abs=1e-6)


def test_loss_is_differentiable():
    loss_fn = _make_loss()
    z = torch.zeros(4, requires_grad=True)
    hard = torch.tensor([0.0, 1.0, 0.0, 1.0])
    soft = torch.tensor([0.1, 0.9, 0.2, 0.8])
    out = loss_fn(z, hard, soft)
    out["loss"].backward()
    assert z.grad is not None
    assert torch.isfinite(z.grad).all()
