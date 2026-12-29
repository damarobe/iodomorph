"""Tests for IodoMORPH architecture, resolution transfer, point splatting, dual-isotope isolation, and ablations."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from iodomorph.config import IodoMORPHConfig
from iodomorph.data.schema import PointObservationBatch
from iodomorph.data.synthetic import generate_synthetic_ecosystem_field
from iodomorph.evaluation.experiments import ABLATION_VARIANTS
from iodomorph.models.iodomorph import IodoMORPH
from iodomorph.physics.projection import compute_inventory
from iodomorph.training.losses import compute_iodomorph_loss
from iodomorph.training.trainer import forward_sample_iodomorph


def test_iodomorph_full_algorithm1_forward_and_backward():
    rng = np.random.default_rng(13)
    sample = generate_synthetic_ecosystem_field(rng, nz=4, height=8, width=8, dt_days=30.0, include_dual_isotope=True)
    model = IodoMORPH(IodoMORPHConfig.compact())
    model.train()

    out = forward_sample_iodomorph(model, sample, device=torch.device("cpu"), n_samples=2)

    assert out.state_particles.shape == (2, 1, 5, 4, 8, 8)
    assert torch.all(out.state_particles >= 0.0)
    assert out.regime_map.shape == (1, 5, 4, 8, 8)
    assert torch.allclose(out.regime_map.sum(dim=1), torch.ones(1, 4, 8, 8), atol=1e-5)
    assert torch.allclose(out.species_fractions_mean.sum(dim=1), torch.ones(1, 4, 8, 8), atol=1e-5)
    assert out.isotope_output is not None
    assert out.koopman_tau_days is not None

    # Exact inventory closure after conservative projection
    b_prev = compute_inventory(sample.state_t.unsqueeze(0), sample.volumes.unsqueeze(0))
    b_star = compute_inventory(out.state_mean, sample.volumes.unsqueeze(0))
    bf = out.boundary_fluxes
    b_expected = (b_prev + bf["deposition"] + bf["weathering"] - bf["leaching"] - bf["volatilization"] - bf["lateral_export"]).clamp_min(0.0)
    assert torch.allclose(b_star, b_expected, rtol=1e-5)

    # Full Eq. (20) loss backward pass produces finite gradients
    loss, breakdown = compute_iodomorph_loss(out, sample, compute_cal_loss=True)
    assert torch.isfinite(loss)
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert all(np.isfinite(g) for g in grad_norms)


def test_iodomorph_resolution_transfer_zero_shot():
    """Verify the exact same weights run on 4x4, 8x8, and 16x16 grids."""
    model = IodoMORPH(IodoMORPHConfig.compact())
    model.eval()
    rng = np.random.default_rng(71)

    for hw in (4, 8, 16):
        sample = generate_synthetic_ecosystem_field(rng, nz=4, height=hw, width=hw, dt_days=30.0)
        with torch.no_grad():
            out = forward_sample_iodomorph(model, sample, device=torch.device("cpu"), n_samples=2)
        assert out.state_mean.shape == (1, 5, 4, hw, hw)
        assert torch.all(torch.isfinite(out.state_mean))
        assert torch.all(out.state_mean >= 0.0)


def test_irregular_point_splatting_and_no_129_to_127_leakage():
    rng = np.random.default_rng(101)
    sample = generate_synthetic_ecosystem_field(rng, nz=4, height=6, width=6, dt_days=30.0, include_dual_isotope=True)
    model = IodoMORPH(IodoMORPHConfig.compact())
    model.eval()

    # Point observation splatting test
    pts = PointObservationBatch(
        coords=torch.tensor([[[0.0, 0.0, 0.2, 10.0], [0.5, -0.5, 0.6, 15.0]]]),
        values=torch.rand(1, 2, 5),
        obs_mask=torch.ones(1, 2, 5),
        quality=torch.ones(1, 2, 2),
        source_id=torch.tensor([[1, 2]]),
        valid_point=torch.tensor([[True, True]]),
    )
    with torch.no_grad():
        torch.manual_seed(13)
        out_a = model(
            state_t=sample.state_t.unsqueeze(0),
            forcing=sample.forcing.unsqueeze(0),
            volumes=sample.volumes.unsqueeze(0),
            dt_days=30.0,
            points=pts,
            n_samples=2,
            state_t_129=sample.state_t_129.unsqueeze(0),
            external_source_129=sample.external_source_129.unsqueeze(0),
        )
        # Perturb 129I inputs massively -> 127I prediction MUST be bit-for-bit identical!
        torch.manual_seed(13)
        out_b = model(
            state_t=sample.state_t.unsqueeze(0),
            forcing=sample.forcing.unsqueeze(0),
            volumes=sample.volumes.unsqueeze(0),
            dt_days=30.0,
            points=pts,
            n_samples=2,
            state_t_129=sample.state_t_129.unsqueeze(0) * 100.0,
            external_source_129=sample.external_source_129.unsqueeze(0) * 50.0,
        )
    assert torch.allclose(out_a.state_mean, out_b.state_mean, atol=1e-6)
    assert out_b.isotope_output["ratio_mean"].item() > out_a.isotope_output["ratio_mean"].item()


@pytest.mark.parametrize("variant", ABLATION_VARIANTS)
def test_all_table6_ablation_variants(variant: str):
    rng = np.random.default_rng(13)
    sample = generate_synthetic_ecosystem_field(rng, nz=3, height=6, width=6, dt_days=30.0, include_dual_isotope=True)
    cfg = IodoMORPHConfig.compact().as_ablation(variant)
    model = IodoMORPH(cfg)
    out = forward_sample_iodomorph(model, sample, device=torch.device("cpu"), n_samples=2)
    loss, _ = compute_iodomorph_loss(out, sample)
    assert torch.isfinite(loss)
    loss.backward()
    if variant == "no_conservative_projection":
        assert out.pci.item() == 0.0
    if variant == "no_koopman":
        assert out.koopman_tau_days is None
