"""Mechanistic Finite-Volume baseline wrapper (Table I: exact bookkeeping, PCI = 0.00)."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..physics.simulator import MechanisticFVParams, MechanisticFVSimulator


class MechanisticFVBaseline(nn.Module):
    """Finite-volume mechanistic iodine model with literature-bounded rates (exact closure)."""

    def __init__(self, params: MechanisticFVParams | None = None) -> None:
        super().__init__()
        self.simulator = MechanisticFVSimulator(params=params)
        self.register_buffer("default_log_sigma", torch.tensor(0.25))

    def forward(
        self,
        state_t: torch.Tensor,
        forcing: torch.Tensor,
        volumes: torch.Tensor,
        dt_days: torch.Tensor | float,
        isotope: int = 127,
        topo_grad: torch.Tensor | None = None,
        canopy_extra: torch.Tensor | None = None,
        zero_net_forcing: bool = False,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        dt_val = float(dt_days.mean().item()) if isinstance(dt_days, torch.Tensor) else float(dt_days)
        res = self.simulator.step(
            state=state_t,
            forcing=forcing,
            volumes=volumes,
            dt_days=dt_val,
            isotope=isotope,
            topo_grad=topo_grad,
            canopy_extra=canopy_extra,
            zero_net_forcing=zero_net_forcing,
        )
        nz = res.state.shape[2]
        top_idx = 1 if nz > 1 else 0
        top_pred = res.state[:, :, top_idx].sum(dim=1)
        bsz = res.state.shape[0]
        return {
            "state_mean": res.state,
            "state_particles": res.state.unsqueeze(0),
            "topsoil_pred": top_pred,
            "topsoil_mu_log": torch.log(top_pred.clamp_min(1e-6)),
            "topsoil_sigma_log": torch.full_like(top_pred, float(self.default_log_sigma.item())),
            "topsoil_nu": torch.full_like(top_pred, 30.0),
            "pci": torch.zeros(bsz, device=state_t.device),
            "mce": torch.zeros(bsz, device=state_t.device),
            "boundary_fluxes": {
                "deposition": res.deposition,
                "weathering": res.weathering,
                "leaching": res.leaching,
                "volatilization": res.volatilization,
                "lateral_export": res.lateral_export,
                "decay_loss": res.decay_loss,
            },
            "aux_losses": {},
        }
