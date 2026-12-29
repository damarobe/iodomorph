"""Atmosphere-canopy-soil volatilization and boundary-flux gateway (Sec. III.G, Eqs. 18-19)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import FORCING_INDEX


class VolatilizationBoundaryGateway(nn.Module):
    """Explicit non-negative boundary-flux gates for ecosystem iodine closure (Eq. 5).

    Eq. (18): F_{soil->atm} = softplus(g_s(H_surf, T, theta_w, SOC, DOC, pH))
    Eq. (19): F_{can->atm}  = softplus(g_c(H_can,  T, VPD, LAI, phenology))

    Also models atmospheric deposition partitioning (D_wet, D_dry -> canopy + soil),
    minor weathering input W, deep drainage/leaching L, and lateral export E so the
    complete budget terms of Eq. (5) are explicit and auditable.
    """

    SOIL_KEYS: tuple[str, ...] = ("T", "theta_w", "SOC", "DOC", "pH")

    def __init__(
        self,
        d_local: int = 128,
        hidden_dim: int = 48,
        use_volatilization: bool = True,
    ) -> None:
        super().__init__()
        self.use_volatilization = use_volatilization

        # Soil-to-atmosphere volatilization gate g_s (Eq. 18)
        self.soil_vol_gate = nn.Sequential(
            nn.Conv2d(d_local + len(self.SOIL_KEYS), hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
        )
        nn.init.constant_(self.soil_vol_gate[-1].bias, -2.0)

        # Canopy-to-atmosphere volatilization gate g_c (Eq. 19)
        # Inputs: H_can + [T, VPD, LAI, phenology]
        self.canopy_vol_gate = nn.Sequential(
            nn.Conv2d(d_local + 4, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
        )
        nn.init.constant_(self.canopy_vol_gate[-1].bias, -2.5)

        # Deposition gate mapping (D_wet, D_dry) -> canopy capture fraction & efficiency
        self.dep_gate = nn.Sequential(
            nn.Conv2d(d_local + 2, 32, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(32, 2, kernel_size=1),
        )
        nn.init.zeros_(self.dep_gate[-1].weight)
        nn.init.zeros_(self.dep_gate[-1].bias)

        # Drainage / leaching gate at bottom horizon (z = Nz - 1)
        self.leach_gate = nn.Sequential(
            nn.Conv2d(d_local + 3, hidden_dim, kernel_size=1),  # [H_bot, Q, theta_w, pH]
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
        )
        nn.init.constant_(self.leach_gate[-1].bias, -1.2)

        # Lateral export & mineral weathering gates
        self.lateral_gate = nn.Sequential(
            nn.Conv2d(d_local + 2, 32, kernel_size=1),  # [H_mean, Q_mean, |grad_h|]
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        nn.init.constant_(self.lateral_gate[-1].bias, -2.0)

        self.weathering_rate_raw = nn.Parameter(torch.tensor(-8.0))

    def forward(
        self,
        h_local: torch.Tensor,
        forcing: torch.Tensor,
        volumes: torch.Tensor,
        dt_days: torch.Tensor,
        canopy_extra: torch.Tensor | None = None,
        topo_grad: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict non-negative boundary fluxes integrated over dt_days (in FP32)."""
        bsz, _, nz, height, width = h_local.shape
        device = h_local.device
        dt = dt_days.to(device=device, dtype=torch.float32).reshape(bsz)
        dt_map = dt.view(bsz, 1, 1)

        z_soil = 1 if nz > 1 else 0
        h_surf = h_local[:, :, z_soil]
        h_can = h_local[:, :, 0]
        h_bot = h_local[:, :, -1]

        # 1. Atmospheric deposition D_t (directly anchored to observed D_wet + D_dry)
        d_wet = forcing[:, FORCING_INDEX["D_wet"], 0].clamp_min(0.0)  # (B, H, W)
        d_dry = forcing[:, FORCING_INDEX["D_dry"], 0].clamp_min(0.0)
        dep_in = torch.cat([h_can, d_wet.unsqueeze(1), d_dry.unsqueeze(1)], dim=1)
        dep_out = self.dep_gate(dep_in)
        canopy_capture = torch.sigmoid(dep_out[:, 0])               # (B, H, W)
        dep_scale = 0.5 + torch.sigmoid(dep_out[:, 1])              # centered at 1.0 in [0.5, 1.5]
        dep_map = ((d_wet + d_dry) * dep_scale).float() * dt_map
        deposition = dep_map.reshape(bsz, -1).sum(dim=-1)

        # 2. Volatilization gates (Eqs. 18-19)
        if self.use_volatilization:
            soil_idx = [FORCING_INDEX[k] for k in self.SOIL_KEYS]
            soil_cov = forcing[:, soil_idx, z_soil].clone()
            soil_cov[:, 0] = soil_cov[:, 0] / 20.0
            soil_cov[:, 2] = torch.log1p(soil_cov[:, 2].clamp_min(0.0))
            soil_cov[:, 3] = torch.log1p(soil_cov[:, 3].clamp_min(0.0))
            f_soil = F.softplus(self.soil_vol_gate(torch.cat([h_surf, soil_cov], dim=1))).squeeze(1).float()

            t_can = forcing[:, FORCING_INDEX["T"], 0] / 20.0
            vpd = forcing[:, FORCING_INDEX["VPD"], 0].clamp_min(0.0)
            if canopy_extra is not None:
                lai = canopy_extra[:, 0].to(h_local.dtype) / 5.0
                phen = canopy_extra[:, 1].to(h_local.dtype)
            else:
                lai = torch.full((bsz, height, width), 0.8, device=device, dtype=h_local.dtype)
                phen = torch.full((bsz, height, width), 0.7, device=device, dtype=h_local.dtype)
            can_cov = torch.stack([t_can, vpd, lai, phen], dim=1)
            f_can = F.softplus(self.canopy_vol_gate(torch.cat([h_can, can_cov], dim=1))).squeeze(1).float()
            # Multiply by dt and cap rate per day smoothly to avoid runaway at 100-y horizon
            soil_vol_map = f_soil * dt_map * 0.01
            canopy_vol_map = f_can * dt_map * 0.01
            volatilization = (soil_vol_map + canopy_vol_map).reshape(bsz, -1).sum(dim=-1)
        else:
            soil_vol_map = torch.zeros((bsz, height, width), device=device, dtype=torch.float32)
            canopy_vol_map = torch.zeros((bsz, height, width), device=device, dtype=torch.float32)
            volatilization = torch.zeros(bsz, device=device, dtype=torch.float32)

        # 3. Deep drainage / leaching L_t
        q_bot = forcing[:, FORCING_INDEX["Q"], -1].clamp_min(0.0)
        th_bot = forcing[:, FORCING_INDEX["theta_w"], -1]
        ph_bot = forcing[:, FORCING_INDEX["pH"], -1]
        leach_in = torch.cat([h_bot, torch.stack([q_bot / 5.0, th_bot, ph_bot / 7.0], dim=1)], dim=1)
        leach_rate = F.softplus(self.leach_gate(leach_in)).squeeze(1).float() * q_bot.float()
        leaching = (leach_rate * dt_map * 0.01).reshape(bsz, -1).sum(dim=-1)

        # 4. Lateral export E_t
        h_mean = h_local.mean(dim=2)
        q_mean = forcing[:, FORCING_INDEX["Q"]].mean(dim=1).clamp_min(0.0)
        if topo_grad is not None:
            grad_mag = torch.sqrt((topo_grad[:, 0] ** 2 + topo_grad[:, 1] ** 2).clamp_min(1e-8)).to(h_local.dtype)
        else:
            grad_mag = torch.zeros((bsz, height, width), device=device, dtype=h_local.dtype)
        lat_in = torch.cat([h_mean, torch.stack([q_mean / 5.0, grad_mag], dim=1)], dim=1)
        lat_rate = F.softplus(self.lateral_gate(lat_in)).squeeze(1).float() * q_mean.float()
        lateral_export = (lat_rate * dt_map * 0.005).reshape(bsz, -1).sum(dim=-1)

        # 5. Minor weathering input W_t
        w_rate = F.softplus(self.weathering_rate_raw).float()
        vol_bot = torch.broadcast_to(volumes.float(), (bsz, 1, nz, height, width))[:, 0, -1]
        weathering = (w_rate * vol_bot * dt_map * 0.01).reshape(bsz, -1).sum(dim=-1)

        return {
            "deposition": deposition,
            "weathering": weathering,
            "leaching": leaching,
            "volatilization": volatilization,
            "lateral_export": lateral_export,
            "soil_vol_map": soil_vol_map,
            "canopy_vol_map": canopy_vol_map,
            "canopy_capture": canopy_capture,
        }
