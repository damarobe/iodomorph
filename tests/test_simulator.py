"""Tests for the 3D finite-volume mechanistic iodine simulator."""

from __future__ import annotations

import math

import numpy as np
import torch

from iodomorph.constants import LAMBDA_129_PER_DAY
from iodomorph.data.synthetic import generate_synthetic_ecosystem_field
from iodomorph.physics.projection import compute_inventory
from iodomorph.physics.simulator import (
    MechanisticFVSimulator,
    coarsen_field_conservative,
    refine_field_conservative,
)


def test_fv_simulator_exact_mass_balance_and_nonnegativity():
    rng = np.random.default_rng(13)
    sample = generate_synthetic_ecosystem_field(rng, nz=4, height=6, width=6, dt_days=30.0)
    sim = MechanisticFVSimulator()

    for dt in (1.0, 30.0, 365.25 * 10.0):
        res = sim.step(
            state=sample.state_t.unsqueeze(0),
            forcing=sample.forcing.unsqueeze(0),
            volumes=sample.volumes.unsqueeze(0),
            dt_days=dt,
            isotope=127,
            topo_grad=sample.topo_grad.unsqueeze(0),
            canopy_extra=sample.canopy_extra.unsqueeze(0),
        )
        assert torch.all(res.state >= 0.0)
        b0 = compute_inventory(sample.state_t.unsqueeze(0), sample.volumes.unsqueeze(0))
        b1 = compute_inventory(res.state, sample.volumes.unsqueeze(0))
        expected = b0 + res.deposition + res.weathering - res.leaching - res.volatilization - res.lateral_export
        rel_err = float((b1 - expected).abs().item() / (expected.abs().item() + 1e-8))
        assert rel_err < 1e-5, f"FV mass balance violated at dt={dt}: rel_err={rel_err}"


def test_fv_zero_forcing_exact_invariance_and_i129_decay():
    rng = np.random.default_rng(29)
    sample = generate_synthetic_ecosystem_field(rng, nz=4, height=4, width=4, dt_days=365.25)
    sim = MechanisticFVSimulator()

    # 127I under zero net forcing: exact total inventory preservation over 100 years
    res127 = sim.step(
        state=sample.state_t.unsqueeze(0),
        forcing=sample.forcing.unsqueeze(0),
        volumes=sample.volumes.unsqueeze(0),
        dt_days=365.25 * 100.0,
        isotope=127,
        zero_net_forcing=True,
    )
    b0 = compute_inventory(sample.state_t.unsqueeze(0), sample.volumes.unsqueeze(0)).item()
    b1 = compute_inventory(res127.state, sample.volumes.unsqueeze(0)).item()
    assert abs(b1 - b0) / b0 < 1e-6

    # 129I analytical radioactive decay check over 1e6 years
    dt_long = 1.0e6 * 365.25
    res129 = sim.step(
        state=sample.state_t.unsqueeze(0),
        forcing=sample.forcing.unsqueeze(0),
        volumes=sample.volumes.unsqueeze(0),
        dt_days=dt_long,
        isotope=129,
        zero_net_forcing=True,
    )
    b1_129 = compute_inventory(res129.state, sample.volumes.unsqueeze(0)).item()
    expected_ratio = math.exp(-LAMBDA_129_PER_DAY * dt_long)
    assert abs((b1_129 / b0) - expected_ratio) < 1e-5


def test_conservative_coarsening_and_refinement():
    torch.manual_seed(47)
    x = torch.rand(2, 5, 4, 8, 8)
    v = torch.rand(2, 1, 4, 8, 8) + 0.2
    b_orig = compute_inventory(x, v)

    x_c, v_c = coarsen_field_conservative(x, v, factor=2)
    assert x_c.shape == (2, 5, 4, 4, 4)
    assert torch.allclose(compute_inventory(x_c, v_c), b_orig, rtol=1e-5)

    x_f, v_f = refine_field_conservative(x, v, factor=2)
    assert x_f.shape == (2, 5, 4, 16, 16)
    assert torch.allclose(compute_inventory(x_f, v_f), b_orig, rtol=1e-5)
