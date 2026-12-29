"""Conditional flow-matching state assimilator (Sec. III.H, Eq. 20 / eq:flowmatching)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _TimeSinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=tau.device, dtype=tau.dtype) / max(1, half - 1)
        )
        args = tau.reshape(-1, 1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ConditionalFlowMatchingAssimilator(nn.Module):
    """Generates posterior latent field ensembles given sparse observations and masks.

    Training objective Eq. (20 / eq:flowmatching):
        L_FM = E_{tau, xi_0, xi_1} || v_theta(xi_tau, tau, c_obs) - (xi_1 - xi_0) ||_2^2
    where xi_tau = (1 - tau) * xi_0 + tau * xi_1 is the optimal-transport conditional path.

    When ``use_flow_matching=False`` (ablation: "Deterministic assimilation"), falls back
    to an amortized deterministic encoder producing a single point estimate.
    """

    def __init__(
        self,
        d_local: int = 128,
        flow_width: int = 192,
        n_forcing: int = 13,
        use_flow_matching: bool = True,
        ode_steps: int = 10,
    ) -> None:
        super().__init__()
        self.d_local = d_local
        self.flow_width = flow_width
        self.use_flow_matching = use_flow_matching
        self.ode_steps = ode_steps

        # Context encoder c_obs from [H_0, a_0, forcing]
        self.cond_proj = nn.Sequential(
            nn.Conv3d(d_local + 1 + n_forcing, d_local, kernel_size=1),
            nn.GELU(),
        )

        # Target variational encoder (for real records without complete ground-truth states)
        self.var_mean = nn.Conv3d(d_local, d_local, kernel_size=1)
        self.var_logstd = nn.Conv3d(d_local, d_local, kernel_size=1)
        nn.init.constant_(self.var_logstd.bias, -2.0)

        # Deterministic fallback head (used only when use_flow_matching=False)
        self.det_head = nn.Sequential(
            nn.Conv3d(d_local * 2, flow_width, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(flow_width, d_local, kernel_size=1),
        )

        # Conditional velocity field v_theta(xi_tau, tau, c_obs) with width = flow_width (192)
        self.tau_emb = _TimeSinusoidalEmbedding(32)
        self.tau_mlp = nn.Sequential(nn.Linear(32, flow_width), nn.GELU(), nn.Linear(flow_width, flow_width))
        self.vel_in = nn.Conv3d(d_local * 2 + 1, flow_width, kernel_size=3, padding=1)
        self.vel_mid = nn.Sequential(
            nn.GroupNorm(num_groups=min(8, flow_width), num_channels=flow_width),
            nn.GELU(),
            nn.Conv3d(flow_width, flow_width, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(8, flow_width), num_channels=flow_width),
            nn.GELU(),
        )
        self.vel_out = nn.Conv3d(flow_width, d_local, kernel_size=1)

    def _build_context(
        self,
        h_obs: torch.Tensor,
        obs_info: torch.Tensor,
        forcing: torch.Tensor,
    ) -> torch.Tensor:
        f_scaled = torch.tanh(forcing / 25.0)
        return self.cond_proj(torch.cat([h_obs, obs_info, f_scaled], dim=1))

    def velocity(
        self,
        xi_tau: torch.Tensor,
        tau: torch.Tensor,
        c_obs: torch.Tensor,
        obs_info: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate conditional velocity field v_theta(xi_tau, tau, c_obs)."""
        bsz = xi_tau.shape[0]
        t_feat = self.tau_mlp(self.tau_emb(tau.reshape(bsz))).view(bsz, self.flow_width, 1, 1, 1)
        h = self.vel_in(torch.cat([xi_tau, c_obs, obs_info], dim=1)) + t_feat
        h = h + self.vel_mid(h)
        return self.vel_out(h)

    def flow_matching_loss(
        self,
        h_obs: torch.Tensor,
        obs_info: torch.Tensor,
        forcing: torch.Tensor,
        xi_target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute Eq. (20 / eq:flowmatching) conditional OT flow-matching loss."""
        if not self.use_flow_matching:
            return torch.tensor(0.0, device=h_obs.device, dtype=h_obs.dtype)

        c_obs = self._build_context(h_obs, obs_info, forcing)
        if xi_target is None:
            # Variational residual target when complete latent state is unavailable (Sec. III.H)
            mu = 0.1 * self.var_mean(c_obs)
            std = torch.exp(self.var_logstd(c_obs).clamp(-4.0, 0.2)) * (1.0 - 0.7 * obs_info)
            xi_1 = (mu + std * torch.randn_like(mu)).detach()
        else:
            xi_1 = (xi_target - h_obs).detach()

        xi_0 = torch.randn_like(xi_1) * 0.25
        tau = torch.rand(xi_1.shape[0], device=xi_1.device, dtype=xi_1.dtype)
        tau_view = tau.view(-1, 1, 1, 1, 1)
        xi_tau = (1.0 - tau_view) * xi_0 + tau_view * xi_1
        target_vel = xi_1 - xi_0
        pred_vel = self.velocity(xi_tau, tau, c_obs, obs_info)
        return F.mse_loss(pred_vel, target_vel)

    def sample_posterior(
        self,
        h_obs: torch.Tensor,
        obs_info: torch.Tensor,
        forcing: torch.Tensor,
        n_samples: int = 2,
        n_steps: int | None = None,
    ) -> torch.Tensor:
        """Integrate d(xi)/d(tau) = v_theta(xi, tau, c_obs) to draw M posterior latent particles.

        Returns:
            particles: Tensor of shape (M, B, d_local, Nz, H, W).
        """
        c_obs = self._build_context(h_obs, obs_info, forcing)

        if not self.use_flow_matching:
            # Deterministic amortized imputation (ablation)
            det = h_obs + self.det_head(torch.cat([h_obs, c_obs], dim=1))
            return det.unsqueeze(0).expand(n_samples, -1, -1, -1, -1, -1).contiguous()

        steps = n_steps or self.ode_steps
        dt = 1.0 / float(steps)
        bsz = h_obs.shape[0]
        # Batch all M particles together for fast parallel integration
        c_rep = c_obs.unsqueeze(0).expand(n_samples, -1, -1, -1, -1, -1).reshape(n_samples * bsz, *h_obs.shape[1:])
        a_rep = obs_info.unsqueeze(0).expand(n_samples, -1, -1, -1, -1, -1).reshape(n_samples * bsz, *obs_info.shape[1:])
        h_rep = h_obs.unsqueeze(0).expand(n_samples, -1, -1, -1, -1, -1).reshape(n_samples * bsz, *h_obs.shape[1:])

        # Start from Gaussian prior residual xi_0 ~ N(0, 0.25^2 I)
        xi = torch.randn_like(h_rep) * 0.25
        # Heun (RK2) integration from tau=0 to tau=1
        for s in range(steps):
            t0 = torch.full((n_samples * bsz,), s * dt, device=h_obs.device, dtype=h_obs.dtype)
            t1 = torch.full((n_samples * bsz,), (s + 1) * dt, device=h_obs.device, dtype=h_obs.dtype)
            v0 = self.velocity(xi, t0, c_rep, a_rep)
            xi_euler = xi + dt * v0
            v1 = self.velocity(xi_euler, t1, c_rep, a_rep)
            xi = xi + 0.5 * dt * (v0 + v1)

        # Add generative posterior residual weighted by local observation sparsity (1 - 0.7 * a_0)
        posterior = h_rep + (1.0 - 0.7 * a_rep) * xi
        return posterior.reshape(n_samples, bsz, *h_obs.shape[1:])
