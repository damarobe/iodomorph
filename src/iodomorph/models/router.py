"""Redox-organic regime router (Sec. III.B, Eq. 9)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import FORCING_INDEX


class RedoxOrganicRegimeRouter(nn.Module):
    """Learns soft geochemical regime weights rho(r, z, t) in Delta^{K-1} (Eq. 9).

    Conditioned on [H_0, pH, Eh, SOC, DOC, theta_w, T] without supervised regime labels.
    Includes entropy regularization (anti-collapse) and 3D total-variation smoothness.
    """

    GEOCHEM_KEYS: tuple[str, ...] = ("pH", "Eh", "SOC", "DOC", "theta_w", "T")

    def __init__(
        self,
        d_local: int = 128,
        n_regimes: int = 5,
        hidden_dim: int = 64,
        tv_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_regimes = n_regimes
        self.tv_weight = tv_weight
        in_ch = d_local + len(self.GEOCHEM_KEYS)
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=1),
            nn.GELU(),
            nn.Conv3d(hidden_dim, n_regimes, kernel_size=1),
        )

    def forward(
        self,
        h_local: torch.Tensor,
        forcing: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (rho, reg_loss).

        Args:
            h_local: Local latent field (B, d_local, Nz, H, W).
            forcing: Environmental forcing (B, 13, Nz, H, W).

        Returns:
            rho: Soft regime probabilities (B, K, Nz, H, W), summing to 1 along dim=1.
            reg_loss: Scalar entropy + mild 3D total-variation regularization loss.
        """
        idx = [FORCING_INDEX[k] for k in self.GEOCHEM_KEYS]
        geochem = forcing[:, idx]
        # Scale Eh (mV) so it has O(1) magnitude alongside pH, SOC, T
        geochem = geochem.clone()
        geochem[:, 1] = geochem[:, 1] / 250.0
        geochem[:, 2] = torch.log1p(geochem[:, 2].clamp_min(0.0))
        geochem[:, 3] = torch.log1p(geochem[:, 3].clamp_min(0.0))
        geochem[:, 5] = geochem[:, 5] / 20.0

        logits = self.net(torch.cat([h_local, geochem], dim=1))
        rho = F.softmax(logits, dim=1)

        # Entropy regularization: prevent premature collapse of batch/domain usage to 1 expert
        mean_rho = rho.mean(dim=(0, 2, 3, 4)).clamp_min(1e-7)
        usage_entropy = -(mean_rho * mean_rho.log()).sum()
        max_entropy = torch.log(torch.tensor(float(self.n_regimes), device=rho.device, dtype=rho.dtype))
        # Penalize distance from balanced macro-usage while allowing sharp local assignments
        entropy_loss = (max_entropy - usage_entropy).clamp_min(0.0)

        # Mild 3D total-variation smoothness penalty on regime maps
        tv = torch.tensor(0.0, device=rho.device, dtype=rho.dtype)
        if rho.shape[2] > 1:
            tv = tv + (rho[:, :, 1:, :, :] - rho[:, :, :-1, :, :]).abs().mean()
        if rho.shape[3] > 1:
            tv = tv + (rho[:, :, :, 1:, :] - rho[:, :, :, :-1, :]).abs().mean()
        if rho.shape[4] > 1:
            tv = tv + (rho[:, :, :, :, 1:] - rho[:, :, :, :, :-1]).abs().mean()

        reg_loss = entropy_loss + self.tv_weight * tv
        return rho, reg_loss
