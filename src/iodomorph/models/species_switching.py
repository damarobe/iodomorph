"""Context-dependent species-switching operator (Sec. III.F, Eqs. 16-17)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import FORCING_INDEX, NUM_SPECIES


class SpeciesSwitchingOperator(nn.Module):
    """Transforms species fractions p_j in Delta^{S-1} conditioned on local soil chemistry.

    Eq. (16): A_j = f_A([H_j, pH, Eh, SOC, DOC, Fe, Al, T, theta_w])
    Eq. (17): p_j^+ = softmax(A_j log(p_j + eps))

    Includes a short-Delta_t diagonal-dominance regularizer to prevent unphysical
    instantaneous complete redistribution.
    """

    CHEM_KEYS: tuple[str, ...] = ("pH", "Eh", "SOC", "DOC", "Fe", "Al", "T", "theta_w")

    def __init__(
        self,
        d_local: int = 128,
        n_species: int = NUM_SPECIES,
        hidden_dim: int = 64,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.n_species = n_species
        self.eps = eps
        in_ch = d_local + len(self.CHEM_KEYS) + 1  # +1 for log1p(dt)
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(hidden_dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(hidden_dim, n_species * n_species, kernel_size=1),
        )
        # Initialize delta_A near zero so A_j starts near identity (stable short-dt behavior)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        p_prev: torch.Tensor,
        h_local: torch.Tensor,
        forcing: torch.Tensor,
        dt_days: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute updated species fractions p_plus, transition matrix A, and diag-dom reg loss.

        Args:
            p_prev: Normalized species fractions (B, S, Nz, H, W), summing to 1 along dim=1.
            h_local: Local latent field (B, d_local, Nz, H, W).
            forcing: Environmental forcing (B, 13, Nz, H, W).
            dt_days: Forecast interval in days (B,).

        Returns:
            p_plus: Updated fractions (B, S, Nz, H, W).
            a_mat: Transition matrices (B, S, S, Nz, H, W).
            diag_dom_loss: Scalar short-dt diagonal-dominance regularization penalty.
        """
        bsz, _, nz, height, width = h_local.shape
        device, dtype = h_local.device, h_local.dtype

        idx = [FORCING_INDEX[k] for k in self.CHEM_KEYS]
        chem = forcing[:, idx].to(dtype).clone()
        chem[:, 1] = chem[:, 1] / 250.0                   # Eh
        chem[:, 2] = torch.log1p(chem[:, 2].clamp_min(0.0))  # SOC
        chem[:, 3] = torch.log1p(chem[:, 3].clamp_min(0.0))  # DOC
        chem[:, 4] = torch.log1p(chem[:, 4].clamp_min(0.0))  # Fe
        chem[:, 5] = torch.log1p(chem[:, 5].clamp_min(0.0))  # Al
        chem[:, 6] = chem[:, 6] / 20.0                    # T

        dt = dt_days.to(device=device, dtype=dtype).reshape(bsz, 1, 1, 1, 1)
        dt_feat = (torch.log1p(dt.clamp_min(0.0)) / 5.0).expand(bsz, 1, nz, height, width)

        delta_a = self.net(torch.cat([h_local, chem, dt_feat], dim=1))
        delta_a = delta_a.view(bsz, self.n_species, self.n_species, nz, height, width)

        # Scale deviation smoothly with dt: as dt -> 0, A -> I
        dt_scale = torch.tanh(dt / 10.0).view(bsz, 1, 1, 1, 1, 1)
        eye = torch.eye(self.n_species, device=device, dtype=dtype).view(1, self.n_species, self.n_species, 1, 1, 1)
        a_mat = eye + dt_scale * delta_a

        # Eq. (17): p_j^+ = softmax(A_j log(p_j + eps))
        log_p = torch.log(p_prev.to(dtype).clamp_min(0.0) + self.eps)  # (B, S, Nz, H, W)
        logits = torch.einsum("bijzhw,bjzhw->bizhw", a_mat, log_p)
        p_plus = F.softmax(logits, dim=1)

        # Short-dt diagonal-dominance regularizer: penalize large off-diagonal entries at small dt
        off_mask = 1.0 - eye
        short_dt_weight = (1.0 / (1.0 + dt.view(bsz) / 7.0)).view(bsz, 1, 1, 1, 1, 1)
        diag_dom_loss = ((delta_a * off_mask).pow(2) * short_dt_weight).mean()

        return p_plus, a_mat, diag_dom_loss
