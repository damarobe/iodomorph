"""Tests for all 10 Table I baseline models."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from iodomorph.baselines.factory import BASELINE_NAMES, build_baseline
from iodomorph.baselines.tabular_xgb import XGBoostIodineBaseline
from iodomorph.data.synthetic import generate_synthetic_ecosystem_field
from iodomorph.training.losses import compute_baseline_loss


@pytest.mark.parametrize("name", BASELINE_NAMES)
def test_baseline_forward_and_training_step(name: str):
    rng = np.random.default_rng(13)
    s_tr = [generate_synthetic_ecosystem_field(rng, nz=3, height=6, width=6, dt_days=30.0) for _ in range(3)]
    s_va = [generate_synthetic_ecosystem_field(rng, nz=3, height=6, width=6, dt_days=30.0)]

    model = build_baseline(name, compact=True)
    if isinstance(model, XGBoostIodineBaseline):
        model.fit(s_tr, s_va)
        pred = model.predict_sample(s_va[0])
        assert pred["state_mean"].shape == (1, 5, 3, 6, 6)
        assert torch.all(pred["state_mean"] >= 0.0)
        return

    s = s_tr[0]
    out = model(
        state_t=s.state_t.unsqueeze(0),
        forcing=s.forcing.unsqueeze(0),
        volumes=s.volumes.unsqueeze(0),
        dt_days=s.dt_days,
        forcing_mask=s.forcing_mask.unsqueeze(0),
    )
    assert out["state_mean"].shape == (1, 5, 3, 6, 6)
    assert torch.all(torch.isfinite(out["state_mean"]))
    assert torch.all(out["state_mean"] >= 0.0)

    params = [p for p in model.parameters() if p.requires_grad]
    if params:
        loss = compute_baseline_loss(out, s)
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None for p in params)
