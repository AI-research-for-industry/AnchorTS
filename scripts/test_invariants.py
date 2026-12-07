import torch
from anchorts.anchorfuse import AnchorFuse


def test_exact_fallback_at_g_zero():
    torch.manual_seed(42)
    fuse = AnchorFuse(d_model=128, d_event=128, d_phase=22, n_quantiles=9)
    h_base = torch.randn(4, 128)
    phase = torch.randn(4, 22)
    event = torch.randn(4, 128)

    q_pred, q_fallback, gate, align_loss = fuse(
        h_base, phase, event, force_fallback=True
    )
    assert torch.allclose(q_pred, q_fallback, atol=1e-7)
    assert float(gate.abs().max()) == 0.0
    assert float(align_loss) == 0.0


def test_stop_gradient_decoy_barrier():
    torch.manual_seed(42)
    fuse = AnchorFuse(d_model=128, d_event=128, d_phase=22, n_quantiles=9)
    h_base = torch.randn(4, 128, requires_grad=True)
    phase = torch.randn(4, 22)
    event = torch.randn(4, 128)
    decoy = event[torch.randperm(4)]

    _, _, _, align_loss = fuse(h_base, phase, event, decoy=decoy)
    align_loss.backward()
    assert h_base.grad is None or float(h_base.grad.abs().max()) == 0.0


def test_strict_quantile_monotonicity():
    torch.manual_seed(42)
    fuse = AnchorFuse(d_model=128, d_event=128, d_phase=22, n_quantiles=9)
    h_base = torch.randn(8, 128)
    phase = torch.randn(8, 22)
    event = torch.randn(8, 128)
    q_pred, _, _, _ = fuse(h_base, phase, event)
    diffs = q_pred[:, 1:] - q_pred[:, :-1]
    assert (diffs >= 0).all()
