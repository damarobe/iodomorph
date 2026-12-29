"""Operator, Koopman, and physics-informed baselines (Table I): FNO, DeepONet, Koopman AE, KNO, PINO."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import NUM_FORCING, NUM_SPECIES
from ..models.spectral_operator import RegimeMorphingSpectralConv2d
from ..physics.projection import compute_inventory
from .sequence_models import _build_baseline_output


class FNOBaseline(nn.Module):
    """Standard Fourier Neural Operator baseline (Table I: 4 blocks, width=128, 20 modes)."""

    def __init__(
        self,
        n_species: int = NUM_SPECIES,
        n_forcing: int = NUM_FORCING,
        width: int = 128,
        n_blocks: int = 4,
        n_modes: int = 20,
    ) -> None:
        super().__init__()
        self.stem = nn.Conv3d(n_species + n_forcing + 1, width, kernel_size=1)
        self.spec_layers = nn.ModuleList(
            [RegimeMorphingSpectralConv2d(width, n_modes=n_modes, n_regimes=1, use_morphing=False) for _ in range(n_blocks)]
        )
        self.w_layers = nn.ModuleList([nn.Conv3d(width, width, kernel_size=1) for _ in range(n_blocks)])
        self.norms = nn.ModuleList([nn.GroupNorm(min(8, width), width) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.Conv3d(width, width // 2, kernel_size=1), nn.GELU(), nn.Conv3d(width // 2, n_species, kernel_size=1))
        self.log_sigma = nn.Parameter(torch.tensor(-1.2))

    def _forward_state(
        self,
        state_t: torch.Tensor,
        forcing: torch.Tensor,
        dt_days: torch.Tensor | float,
    ) -> torch.Tensor:
        bsz, _, nz, height, width = state_t.shape
        device = state_t.device
        dt = (
            torch.full((bsz,), float(dt_days), device=device)
            if not isinstance(dt_days, torch.Tensor)
            else dt_days.to(device=device, dtype=torch.float32).reshape(bsz)
        )
        dt_ch = (torch.log1p(dt.clamp_min(0.0)) / 5.0).view(bsz, 1, 1, 1, 1).expand(bsz, 1, nz, height, width)
        h = self.stem(torch.cat([torch.log1p(state_t.clamp_min(0.0)), torch.tanh(forcing / 25.0), dt_ch], dim=1))
        for spec, w_conv, norm in zip(self.spec_layers, self.w_layers, self.norms):
            h = h + F.gelu(norm(spec(h, None) + w_conv(h)))
        delta = self.head(h)
        return state_t.clamp_min(1e-6) * torch.exp(2.0 * torch.tanh(delta))

    def forward(
        self,
        state_t: torch.Tensor,
        forcing: torch.Tensor,
        volumes: torch.Tensor,
        dt_days: torch.Tensor | float,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        state_next = self._forward_state(state_t, forcing, dt_days)
        return _build_baseline_output(state_next, self.log_sigma)


class PINOBaseline(FNOBaseline):
    """Physics-Informed FNO (Table I: FNO backbone + soft reaction/transport & mass-balance residuals)."""

    def forward(
        self,
        state_t: torch.Tensor,
        forcing: torch.Tensor,
        volumes: torch.Tensor,
        dt_days: torch.Tensor | float,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        state_next = self._forward_state(state_t, forcing, dt_days)
        # Soft physics residual: mass conservation discrepancy + smooth vertical continuity
        b_prev = compute_inventory(state_t, volumes)
        b_next = compute_inventory(state_next, volumes)
        mass_res = ((b_next - b_prev) / (b_prev.abs() + 1e-4)).pow(2).mean()
        # Reaction-transport smoothness residual along depth
        if state_next.shape[2] > 1:
            z_res = (state_next[:, :, 1:] - state_next[:, :, :-1]).pow(2).mean() * 0.01
        else:
            z_res = torch.tensor(0.0, device=state_t.device)
        return _build_baseline_output(state_next, self.log_sigma, aux_losses={"cons": mass_res + z_res})


class DeepONetBaseline(nn.Module):
    """Branch-Trunk DeepONet baseline (Table I: width=128, 4 layers, interval & coords as trunk)."""

    def __init__(
        self,
        n_species: int = NUM_SPECIES,
        n_forcing: int = NUM_FORCING,
        width: int = 128,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.width = width
        # Branch encodes pooled spatial-forcing summary (resolution independent via adaptive pooling)
        self.branch_pool = nn.AdaptiveAvgPool3d((2, 4, 4))
        branch_in = (n_species + n_forcing) * 2 * 4 * 4
        b_layers: list[nn.Module] = [nn.Linear(branch_in, width), nn.GELU()]
        for _ in range(n_layers - 1):
            b_layers += [nn.Linear(width, width), nn.GELU()]
        self.branch = nn.Sequential(*b_layers)

        # Trunk encodes query coordinate (x, y, z), local forcing, and forecast interval log1p(dt)
        trunk_in = 4 + n_forcing
        t_layers: list[nn.Module] = [nn.Linear(trunk_in, width), nn.GELU()]
        for _ in range(n_layers - 1):
            t_layers += [nn.Linear(width, width), nn.GELU()]
        self.trunk = nn.Sequential(*t_layers)

        self.out_head = nn.Linear(width, n_species)
        self.log_sigma = nn.Parameter(torch.tensor(-1.2))

    def forward(
        self,
        state_t: torch.Tensor,
        forcing: torch.Tensor,
        volumes: torch.Tensor,
        dt_days: torch.Tensor | float,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        bsz, s_ch, nz, height, width = state_t.shape
        device = state_t.device
        dt = (
            torch.full((bsz,), float(dt_days), device=device)
            if not isinstance(dt_days, torch.Tensor)
            else dt_days.to(device=device, dtype=torch.float32).reshape(bsz)
        )

        # Branch features: (B, width)
        bf = torch.cat([torch.log1p(state_t.clamp_min(0.0)), torch.tanh(forcing / 25.0)], dim=1)
        b_vec = self.branch(self.branch_pool(bf).reshape(bsz, -1))  # (B, width)

        # Trunk features per query point: (B, Nz*H*W, trunk_in)
        zs = torch.linspace(0.0, 1.0, nz, device=device)
        ys = torch.linspace(-1.0, 1.0, height, device=device)
        xs = torch.linspace(-1.0, 1.0, width, device=device)
        zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing="ij")
        coords = torch.stack([xx, yy, zz], dim=0).unsqueeze(0).expand(bsz, -1, -1, -1, -1)
        dt_ch = (torch.log1p(dt.clamp_min(0.0)) / 5.0).view(bsz, 1, 1, 1, 1).expand(bsz, 1, nz, height, width)
        t_in = torch.cat([coords, dt_ch, torch.tanh(forcing / 25.0)], dim=1)
        t_in = t_in.permute(0, 2, 3, 4, 1).reshape(bsz, nz * height * width, -1)
        t_vec = self.trunk(t_in)  # (B, N, width)

        # Inner product / Hadamard branch-trunk fusion
        fused = t_vec * b_vec.unsqueeze(1)
        delta_log = self.out_head(fused).reshape(bsz, nz, height, width, s_ch).permute(0, 4, 1, 2, 3)
        state_next = state_t.clamp_min(1e-6) * torch.exp(2.0 * torch.tanh(delta_log))
        return _build_baseline_output(state_next, self.log_sigma)


class KoopmanAEBaseline(nn.Module):
    """Koopman Autoencoder baseline (Table I, Lusch et al. 2018: latent=64, stable spectral penalty)."""

    def __init__(
        self,
        n_species: int = NUM_SPECIES,
        n_forcing: int = NUM_FORCING,
        latent_dim: int = 64,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.enc = nn.Sequential(
            nn.Conv3d(n_species + n_forcing, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(64, latent_dim, kernel_size=1),
        )
        self.dec = nn.Sequential(
            nn.Conv3d(latent_dim, 64, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(64, n_species, kernel_size=1),
        )
        self.k_diag = nn.Parameter(torch.linspace(-2.0, -0.2, latent_dim))
        self.k_skew = nn.Parameter(torch.randn(latent_dim, latent_dim) * 0.02)
        self.b_mat = nn.Parameter(torch.randn(latent_dim, n_forcing) * 0.02)
        self.log_sigma = nn.Parameter(torch.tensor(-1.2))

    def forward(
        self,
        state_t: torch.Tensor,
        forcing: torch.Tensor,
        volumes: torch.Tensor,
        dt_days: torch.Tensor | float,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        bsz, _, nz, height, width = state_t.shape
        device = state_t.device
        dt = (
            torch.full((bsz,), float(dt_days), device=device)
            if not isinstance(dt_days, torch.Tensor)
            else dt_days.to(device=device, dtype=torch.float32).reshape(bsz)
        )
        z = self.enc(torch.cat([torch.log1p(state_t.clamp_min(0.0)), torch.tanh(forcing / 25.0)], dim=1))
        skew = 0.5 * (self.k_skew - self.k_skew.T)
        k_mat = torch.diag(-F.softplus(self.k_diag)) + skew
        dt_yr = (dt / 365.25).view(bsz, 1, 1)
        prop = torch.linalg.matrix_exp(dt_yr * k_mat.unsqueeze(0))  # (B, d, d)
        z_next = torch.bmm(prop, z.reshape(bsz, self.latent_dim, -1)).reshape(bsz, self.latent_dim, nz, height, width)

        u_bar = torch.tanh(forcing.mean(dim=(2, 3, 4)) / 25.0)
        z_next = z_next + (u_bar @ self.b_mat.T).view(bsz, self.latent_dim, 1, 1, 1) * torch.log1p(dt_yr.squeeze(-1)).view(bsz, 1, 1, 1, 1)

        eigvals = torch.linalg.eigvals(k_mat)
        stab_loss = F.relu(eigvals.real + 1e-4).pow(2).sum()

        delta_log = self.dec(z_next)
        state_next = state_t.clamp_min(1e-6) * torch.exp(2.0 * torch.tanh(delta_log))
        return _build_baseline_output(state_next, self.log_sigma, aux_losses={"koopman": stab_loss})


class KNOBaseline(nn.Module):
    """Koopman Neural Operator baseline (Table I, Xiong et al. 2024: 4 spectral blocks, width=128)."""

    def __init__(
        self,
        n_species: int = NUM_SPECIES,
        n_forcing: int = NUM_FORCING,
        width: int = 128,
        n_blocks: int = 4,
        n_modes: int = 16,
    ) -> None:
        super().__init__()
        self.width = width
        self.lift = nn.Conv3d(n_species + n_forcing, width, kernel_size=1)
        self.spec_blocks = nn.ModuleList(
            [RegimeMorphingSpectralConv2d(width, n_modes=n_modes, n_regimes=1, use_morphing=False) for _ in range(n_blocks)]
        )
        # Learnable continuous-time Koopman linear generator on lifted channel space
        self.k_diag = nn.Parameter(torch.linspace(-2.0, -0.1, width))
        self.k_skew = nn.Parameter(torch.randn(width, width) * 0.01)
        self.proj_out = nn.Sequential(nn.Conv3d(width, width // 2, kernel_size=1), nn.GELU(), nn.Conv3d(width // 2, n_species, kernel_size=1))
        self.log_sigma = nn.Parameter(torch.tensor(-1.2))

    def forward(
        self,
        state_t: torch.Tensor,
        forcing: torch.Tensor,
        volumes: torch.Tensor,
        dt_days: torch.Tensor | float,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        bsz, _, nz, height, width = state_t.shape
        device = state_t.device
        dt = (
            torch.full((bsz,), float(dt_days), device=device)
            if not isinstance(dt_days, torch.Tensor)
            else dt_days.to(device=device, dtype=torch.float32).reshape(bsz)
        )
        h = self.lift(torch.cat([torch.log1p(state_t.clamp_min(0.0)), torch.tanh(forcing / 25.0)], dim=1))
        for spec in self.spec_blocks:
            h = h + F.gelu(spec(h, None))

        # Koopman operator step in lifted space
        k_mat = torch.diag(-F.softplus(self.k_diag)) + 0.5 * (self.k_skew - self.k_skew.T)
        dt_yr = (dt / 365.25).view(bsz, 1, 1)
        prop = torch.linalg.matrix_exp(dt_yr * k_mat.unsqueeze(0))
        h_evolved = torch.bmm(prop, h.reshape(bsz, self.width, -1)).reshape(bsz, self.width, nz, height, width)

        eigvals = torch.linalg.eigvals(k_mat)
        stab_loss = F.relu(eigvals.real + 1e-4).pow(2).sum()

        delta_log = self.proj_out(h_evolved)
        state_next = state_t.clamp_min(1e-6) * torch.exp(2.0 * torch.tanh(delta_log))
        return _build_baseline_output(state_next, self.log_sigma, aux_losses={"koopman": stab_loss})
