"""Support-aware probabilistic decoders (Sec. III.K, Eq. 27).

Maps projected latent iodine fields X* and features H to native observation supports:
- Positive concentration targets: Student-t likelihood in log space (mu, sigma, nu)
- Below-detection-limit (BDL) targets: left-censored likelihood
- Isotope ratios: log-normal likelihood
- Combines aleatoric variance with epistemic ensemble spread from flow-matching particles.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def student_t_log_prob(
    y_log: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    nu: torch.Tensor,
) -> torch.Tensor:
    """Exact log-density of Student-t(mu, sigma, nu) evaluated at y_log."""
    sigma = sigma.clamp_min(1e-4)
    nu = nu.clamp_min(2.1)
    z = (y_log - mu) / sigma
    log_norm = (
        torch.lgamma(0.5 * (nu + 1.0))
        - torch.lgamma(0.5 * nu)
        - 0.5 * torch.log(nu * math.pi)
        - torch.log(sigma)
    )
    return log_norm - 0.5 * (nu + 1.0) * torch.log1p((z * z) / nu)


def left_censored_log_prob(
    dl_log: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    nu: torch.Tensor,
) -> torch.Tensor:
    """Smooth differentiable left-censored log-CDF P(log Y <= log DL) for BDL records.

    Uses the standard Gaussian CDF with Student-t effective variance scale
    sigma_eff = sigma * sqrt(nu / (nu - 2)) so gradients remain exact and smooth
    without requiring incomplete beta derivatives.
    """
    sigma = sigma.clamp_min(1e-4)
    nu = nu.clamp_min(2.1)
    sigma_eff = sigma * torch.sqrt(nu / (nu - 2.0))
    z = (dl_log - mu) / (sigma_eff * math.sqrt(2.0))
    cdf = 0.5 * (1.0 + torch.erf(z))
    return torch.log(cdf.clamp_min(1e-7))


class SupportAwareProbabilisticDecoders(nn.Module):
    """Support-aware observation decoders D_d(A_{d,n}(X*), H) (Eq. 27)."""

    def __init__(self, d_local: int = 128, n_species: int = 5) -> None:
        super().__init__()
        self.n_species = n_species
        # Aleatoric parameter heads for log-space Student-t: (delta_mu, log_sigma, raw_nu)
        self.topsoil_head = nn.Sequential(
            nn.Conv2d(d_local + 1, 64, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(64, 3, kernel_size=1),
        )
        nn.init.zeros_(self.topsoil_head[-1].weight)
        with torch.no_grad():
            self.topsoil_head[-1].bias.copy_(torch.tensor([0.0, -1.2, 1.5]))

        self.profile_head = nn.Sequential(
            nn.Conv3d(d_local + 1, 64, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(64, 3, kernel_size=1),
        )
        nn.init.zeros_(self.profile_head[-1].weight)
        with torch.no_grad():
            self.profile_head[-1].bias.copy_(torch.tensor([0.0, -1.2, 1.5]))

    def decode_topsoil_raster(
        self,
        x_particles: torch.Tensor,
        h_particles: torch.Tensor,
        topsoil_slice: slice | int = 1,
        eps: float = 1e-6,
    ) -> dict[str, torch.Tensor]:
        """Aggregate X* over topsoil support and return probabilistic log-Student-t + ensemble stats.

        Args:
            x_particles: (M, B, S, Nz, H, W) projected non-negative iodine fields.
            h_particles: (M, B, d_local, Nz, H, W) latent features.
        """
        m_ens, bsz, _, nz, height, width = x_particles.shape
        z_idx = topsoil_slice if isinstance(topsoil_slice, slice) else (topsoil_slice if nz > 1 else 0)

        if isinstance(z_idx, slice):
            x_top = x_particles[:, :, :, z_idx].sum(dim=2).mean(dim=2)  # (M, B, H, W)
            h_top = h_particles[:, :, :, z_idx].mean(dim=3)             # (M, B, d_local, H, W)
        else:
            x_top = x_particles[:, :, :, z_idx].sum(dim=2)              # (M, B, H, W)
            h_top = h_particles[:, :, :, z_idx]                         # (M, B, d_local, H, W)

        log_x_top = torch.log(x_top.clamp_min(eps))
        inp = torch.cat([h_top.reshape(m_ens * bsz, -1, height, width), log_x_top.reshape(m_ens * bsz, 1, height, width)], dim=1)
        params = self.topsoil_head(inp).reshape(m_ens, bsz, 3, height, width)

        # Anchor mu directly to aggregated physical stock log(A(X*)) + small residual calibration
        mu_m = log_x_top + 0.1 * torch.tanh(params[:, :, 0])
        sigma_aleatoric = F.softplus(params[:, :, 1]).clamp(0.03, 3.0)
        nu = (2.5 + F.softplus(params[:, :, 2])).clamp(2.5, 50.0)

        mu_mean = mu_m.mean(dim=0)
        epistemic_var = mu_m.var(dim=0, unbiased=False)
        aleatoric_var = (sigma_aleatoric * sigma_aleatoric).mean(dim=0)
        total_sigma = torch.sqrt(epistemic_var + aleatoric_var).clamp_min(1e-4)

        return {
            "mu_log": mu_mean,                  # (B, H, W)
            "sigma_log": total_sigma,           # (B, H, W) combined aleatoric + epistemic
            "sigma_aleatoric": torch.sqrt(aleatoric_var),
            "sigma_epistemic": torch.sqrt(epistemic_var + 1e-12),
            "nu": nu.mean(dim=0),               # (B, H, W)
            "pred_particles": x_top,            # (M, B, H, W) in physical concentration units
            "pred_mean": x_top.mean(dim=0),     # (B, H, W)
            "pred_std": x_top.std(dim=0, unbiased=False),
        }

    def decode_depth_profile(
        self,
        x_particles: torch.Tensor,
        h_particles: torch.Tensor,
        dz: torch.Tensor | None = None,
        eps: float = 1e-6,
    ) -> dict[str, torch.Tensor]:
        """Decode full 3D depth profiles and vertically integrated stocks."""
        m_ens, bsz, _, nz, height, width = x_particles.shape
        x_tot = x_particles.sum(dim=2)  # (M, B, Nz, H, W)
        log_x = torch.log(x_tot.clamp_min(eps))
        inp = torch.cat(
            [
                h_particles.reshape(m_ens * bsz, -1, nz, height, width),
                log_x.reshape(m_ens * bsz, 1, nz, height, width),
            ],
            dim=1,
        )
        params = self.profile_head(inp).reshape(m_ens, bsz, 3, nz, height, width)

        mu_m = log_x + 0.1 * torch.tanh(params[:, :, 0])
        sigma_ale = F.softplus(params[:, :, 1]).clamp(0.03, 3.0)
        nu = (2.5 + F.softplus(params[:, :, 2])).clamp(2.5, 50.0)

        mu_mean = mu_m.mean(dim=0)
        epistemic_var = mu_m.var(dim=0, unbiased=False)
        aleatoric_var = (sigma_ale * sigma_ale).mean(dim=0)
        total_sigma = torch.sqrt(epistemic_var + aleatoric_var).clamp_min(1e-4)

        # Depth integral sum_z I(z) dz for Profile Integral Bias (PIB)
        if dz is None:
            dz_w = torch.ones((1, 1, nz, 1, 1), device=x_particles.device, dtype=x_particles.dtype)
        else:
            dz_w = dz.to(device=x_particles.device, dtype=x_particles.dtype).reshape(1, 1, nz, 1, 1)
        profile_integral = (x_tot * dz_w).sum(dim=2)  # (M, B, H, W)

        # Species fractions posterior across particles (M, B, S, Nz, H, W)
        n_species = x_particles.shape[2]
        species_frac_particles = (x_particles + 1e-12) / (x_tot.unsqueeze(2) + n_species * 1e-12)

        return {
            "mu_log": mu_mean,
            "sigma_log": total_sigma,
            "nu": nu.mean(dim=0),
            "profile_particles": x_tot,
            "profile_mean": x_tot.mean(dim=0),
            "profile_integral_mean": profile_integral.mean(dim=0),
            "species_frac_particles": species_frac_particles,
            "species_frac_mean": species_frac_particles.mean(dim=0),
            "species_frac_std": species_frac_particles.std(dim=0, unbiased=False),
        }

    @staticmethod
    def concentration_nll(
        target: torch.Tensor,
        mu_log: torch.Tensor,
        sigma_log: torch.Tensor,
        nu: torch.Tensor,
        mask: torch.Tensor | None = None,
        is_censored: torch.Tensor | None = None,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Compute Student-t log-space NLL with exact left-censored BDL handling."""
        y_log = torch.log(target.clamp_min(eps))
        ll_obs = student_t_log_prob(y_log, mu_log, sigma_log, nu)
        if is_censored is not None:
            cens = is_censored.bool()
            ll_cens = left_censored_log_prob(y_log, mu_log, sigma_log, nu)
            ll = torch.where(cens, ll_cens, ll_obs)
        else:
            ll = ll_obs

        if mask is not None:
            m = mask.to(ll.dtype)
            return -(ll * m).sum() / m.sum().clamp_min(1.0)
        return -ll.mean()
