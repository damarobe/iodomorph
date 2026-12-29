"""Dual-isotope shared dynamics and FP32 ratio head (Sec. III.I, Eqs. 21-23)."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..constants import LAMBDA_129_PER_DAY
from ..physics.projection import compute_inventory


class LowRankIsotopeAdapter(nn.Module):
    """Rank-r LoRA-style adapter capturing source-history differences without duplicating the operator."""

    def __init__(self, channels: int, rank: int = 8) -> None:
        super().__init__()
        self.down = nn.Conv3d(channels, rank, kernel_size=1, bias=False)
        self.act = nn.GELU()
        self.up = nn.Conv3d(rank, channels, kernel_size=1, bias=False)
        # Initialize up-projection to zero so adapter starts as pure shared operator
        nn.init.zeros_(self.up.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.up(self.act(self.down(h)))


class DualIsotopeModule(nn.Module):
    """Applies isotope-specific adapters, external forcing, analytical 129I decay, and FP32 ratio head.

    - Shared operator runs on both 127I and 129I without letting 129I inputs leak into 127I targets.
    - When ``use_isotope_sharing=False`` (ablation), uses an independent high-capacity 129I refinement
      branch rather than low-rank shared adapters.
    """

    def __init__(
        self,
        d_local: int = 128,
        adapter_rank: int = 8,
        use_sharing: bool = True,
    ) -> None:
        super().__init__()
        self.use_sharing = use_sharing
        if use_sharing:
            self.adapter_127 = LowRankIsotopeAdapter(d_local, rank=adapter_rank)
            self.adapter_129 = LowRankIsotopeAdapter(d_local, rank=adapter_rank)
        else:
            # Unshared independent block for 129I (ablation: - isotope sharing)
            self.adapter_127 = nn.Identity()
            self.adapter_129 = nn.Sequential(
                nn.Conv3d(d_local, d_local, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv3d(d_local, d_local, kernel_size=1),
            )

        # Predicts log-scale uncertainty sigma_ratio for log-normal isotope ratio likelihood
        self.ratio_log_sigma = nn.Parameter(torch.tensor(-1.5))

    def adapt_features(self, h: torch.Tensor, isotope: int) -> torch.Tensor:
        if isotope == 127:
            return self.adapter_127(h)
        if isotope == 129:
            return self.adapter_129(h)
        raise ValueError(f"Unsupported isotope {isotope}; expected 127 or 129.")

    @staticmethod
    def apply_source_and_decay(
        x_proposed: torch.Tensor,
        dt_days: torch.Tensor,
        isotope: int = 127,
        external_source: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply Eq. (21) external source and Eq. (22) analytical 129I decay in FP32.

        Returns:
            x_out: Updated field in FP32.
            decay_factor: Scalar decay multiplier exp(-lambda_129 * dt) per batch item (1.0 for 127I).
        """
        with torch.amp.autocast(device_type=x_proposed.device.type, enabled=False):
            x = x_proposed.float()
            bsz = x.shape[0]
            dt = dt_days.to(device=x.device, dtype=torch.float32).reshape(bsz)
            if external_source is not None:
                x = x + external_source.float().clamp_min(0.0) * dt.view(bsz, 1, 1, 1, 1)

            if isotope == 129:
                decay_factor = torch.exp(-LAMBDA_129_PER_DAY * dt)
                x = x * decay_factor.view(bsz, 1, 1, 1, 1)
            else:
                decay_factor = torch.ones(bsz, device=x.device, dtype=torch.float32)
        return x, decay_factor

    def compute_ratio(
        self,
        x_127_particles: torch.Tensor,
        x_129_particles: torch.Tensor,
        volumes: torch.Tensor,
        eps: float = 1e-12,
    ) -> dict[str, torch.Tensor]:
        """Compute Eq. (23) R_hat = B^(129) / (B^(127) + eps) in FP32 across ensemble particles.

        Args:
            x_127_particles: (M, B, 5, Nz, H, W)
            x_129_particles: (M, B, 5, Nz, H, W)
            volumes: (B, 1, Nz, H, W)
        """
        with torch.amp.autocast(device_type=x_127_particles.device.type, enabled=False):
            m_ens, bsz = x_127_particles.shape[0], x_127_particles.shape[1]
            v_exp = volumes.float().unsqueeze(0).expand(m_ens, -1, -1, -1, -1, -1)
            b127 = compute_inventory(
                x_127_particles.float().reshape(m_ens * bsz, *x_127_particles.shape[2:]),
                v_exp.reshape(m_ens * bsz, *volumes.shape[1:]),
            ).reshape(m_ens, bsz)
            b129 = compute_inventory(
                x_129_particles.float().reshape(m_ens * bsz, *x_129_particles.shape[2:]),
                v_exp.reshape(m_ens * bsz, *volumes.shape[1:]),
            ).reshape(m_ens, bsz)
            ratios = b129 / (b127 + eps)  # (M, B)
            log_ratios = torch.log(ratios.clamp_min(eps))
            log_mean = log_ratios.mean(dim=0)
            epistemic_var = log_ratios.var(dim=0, unbiased=False)
            aleatoric_std = torch.exp(self.ratio_log_sigma).clamp(0.02, 3.0)
            total_log_std = torch.sqrt(epistemic_var + aleatoric_std * aleatoric_std)
        return {
            "ratio_particles": ratios,
            "ratio_mean": ratios.mean(dim=0),
            "log_ratio_mean": log_mean,
            "log_ratio_std": total_log_std,
            "b127": b127.mean(dim=0),
            "b129": b129.mean(dim=0),
        }
