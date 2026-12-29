"""Tests for differentiable FP32 weighted water-filling conservative projection."""

from __future__ import annotations

import torch

from iodomorph.physics.projection import (
    ConservativeProjection,
    _WeightedWaterFillingFn,
    compute_inventory,
    compute_mce,
    compute_pci,
    water_filling_projection,
)


def test_water_filling_exact_conservation_and_nonnegativity():
    torch.manual_seed(13)
    bsz, s, nz, h, w = 3, 5, 4, 6, 6
    x_tilde = torch.randn(bsz, s, nz, h, w) * 2.0  # includes negative entries
    volumes = torch.rand(bsz, 1, nz, h, w) * 0.5 + 0.1
    weights = torch.rand(bsz, 1, nz, h, w) * 3.0 + 0.5
    b_target = torch.tensor([12.5, 0.0, 150.0])

    x_star = water_filling_projection(x_tilde, volumes, weights, b_target)

    assert torch.all(x_star >= 0.0)
    b_out = compute_inventory(x_star, volumes)
    rel_err = (b_out - b_target).abs() / (b_target.abs() + 1e-8)
    assert torch.all(rel_err < 1e-6), f"Relative inventory error too large: {rel_err}"
    assert b_out[1].item() == 0.0


def test_confidence_weighting_protects_measured_cells():
    # Two cells with equal volume and identical proposal; cell 0 has high confidence (1.0), cell 1 has low (0.0)
    proj = ConservativeProjection(min_weight=0.25, confidence_scale=4.0)
    x_tilde = torch.tensor([[[[[2.0, 2.0]]]]])   # (1, 1, 1, 1, 2)
    volumes = torch.ones_like(x_tilde)
    conf = torch.tensor([[[[[1.0, 0.0]]]]])
    b_target = torch.tensor([6.0])  # Need +2.0 total mass added

    x_star, pci = proj(x_tilde, volumes, b_target, confidence_field=conf)
    shift_measured = (x_star[0, 0, 0, 0, 0] - 2.0).abs().item()
    shift_unmeasured = (x_star[0, 0, 0, 0, 1] - 2.0).abs().item()

    assert shift_unmeasured > 5.0 * shift_measured
    assert abs(x_star.sum().item() - 6.0) < 1e-6
    assert pci.item() > 0.0


def test_water_filling_autograd_gradcheck():
    torch.manual_seed(29)
    x_tilde = (torch.randn(2, 8, dtype=torch.float64) + 0.5).requires_grad_(True)
    a = (torch.rand(2, 8, dtype=torch.float64) + 0.3).requires_grad_(True)
    w = (torch.rand(2, 8, dtype=torch.float64) + 0.5).requires_grad_(True)
    b_target = torch.tensor([4.2, 6.8], dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        _WeightedWaterFillingFn.apply,
        (x_tilde, a, w, b_target),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_pci_and_mce_diagnostics():
    x_star = torch.tensor([[[[[2.0, 2.0]]]]])
    x_tilde = torch.tensor([[[[[1.5, 2.5]]]]])
    pci = compute_pci(x_star, x_tilde)
    assert abs(pci.item() - 1.0 / 4.0) < 1e-6

    mce = compute_mce(
        b_prev=torch.tensor([10.0]),
        b_proposed=torch.tensor([11.0]),
        deposition=torch.tensor([2.0]),
        weathering=torch.tensor([0.0]),
        leaching=torch.tensor([0.5]),
        volatilization=torch.tensor([0.5]),
        lateral_export=torch.tensor([0.0]),
    )
    # Exact budget: delta_b = 1.0 == D - L - V = 2 - 0.5 - 0.5 = 1.0 => MCE = 0%
    assert mce.item() < 1e-6
