"""Koopman spectral memory for slow iodine storage modes (Sec. III.D, Eqs. 12-14, 21)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class KoopmanSpectralMemory(nn.Module):
    """Evolves slowly varying latent modes via regime-conditioned linear Koopman flow.

    Eq. (12): z_t = Psi(LPF(H_t))
    Eq. (13): z_{t+dt} = exp(dt * K_rho) z_t + B_rho * u_bar_{t:t+dt}
    Eq. (14): tau_j = -1 / (Re(lambda_j) + eps)
    Eq. (21): L_K = sum_j max(0, Re(lambda_j) + eps_K)^2
    """

    def __init__(
        self,
        d_local: int = 128,
        koopman_dim: int = 64,
        n_regimes: int = 5,
        n_forcing: int = 13,
        stability_eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.d_local = d_local
        self.koopman_dim = koopman_dim
        self.n_regimes = n_regimes
        self.stability_eps = stability_eps

        # Learned low-pass filter LPF(H)
        self.lpf = nn.Conv3d(d_local, d_local, kernel_size=3, padding=1, groups=d_local, bias=False)
        nn.init.constant_(self.lpf.weight, 1.0 / 27.0)

        # Encoder Psi and decoder Psi^{-1}
        self.psi_enc = nn.Sequential(
            nn.Conv3d(d_local, koopman_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(koopman_dim, koopman_dim, kernel_size=1),
        )
        self.psi_dec = nn.Sequential(
            nn.Conv3d(koopman_dim, d_local, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(d_local, d_local, kernel_size=1),
        )

        # Regime-conditioned Koopman generators K_k (unit: year^-1 for well-conditioned multi-decade exp)
        # Parameterized as dissipative diagonal + skew-symmetric oscillatory part + small free perturbation
        # so eigenvalues have negative real parts by initialization while still letting L_K guard stability.
        self.k_diag_raw = nn.Parameter(torch.linspace(-4.0, -0.5, koopman_dim).unsqueeze(0).repeat(n_regimes, 1))
        self.k_skew_raw = nn.Parameter(torch.randn(n_regimes, koopman_dim, koopman_dim) * 0.02)
        self.k_free = nn.Parameter(torch.zeros(n_regimes, koopman_dim, koopman_dim))

        # Regime-conditioned forcing injection B_k
        self.b_matrices = nn.Parameter(torch.randn(n_regimes, koopman_dim, n_forcing) * 0.02)

        # Horizon-dependent fusion gate g(dt): small dt -> fast operator, large dt -> Koopman slow field
        self.fusion_gate = nn.Sequential(
            nn.Linear(2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        # Bias slightly negative so short dt favors fast operator initially
        nn.init.constant_(self.fusion_gate[-1].bias, -1.0)

    def _build_regime_generators(self) -> torch.Tensor:
        """Construct K_k matrices of shape (K, d_K, d_K) in year^-1 units."""
        # Dissipative diagonal: -softplus(raw) encourages Re(lambda) <= 0
        diag = -F.softplus(self.k_diag_raw)  # (K, d_K)
        skew = 0.5 * (self.k_skew_raw - self.k_skew_raw.transpose(-1, -2))
        eye = torch.eye(self.koopman_dim, device=diag.device, dtype=diag.dtype).unsqueeze(0)
        k_mats = diag.unsqueeze(-1) * eye + skew + 0.05 * self.k_free
        return k_mats

    def forward(
        self,
        h_fast: torch.Tensor,
        h_prev: torch.Tensor,
        rho: torch.Tensor,
        dt_days: torch.Tensor,
        forcing_summary: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Propagate slow latent modes and fuse with fast operator field.

        Args:
            h_fast: Output of fast spatial neural operator (B, d_local, Nz, H, W).
            h_prev: Input field H_t before fast step (B, d_local, Nz, H, W).
            rho: Regime weights (B, K, Nz, H, W).
            dt_days: Forecast interval in days (B,).
            forcing_summary: Domain-averaged forcing u_bar (B, 13).
        """
        bsz, _, nz, height, width = h_prev.shape
        # 1. Low-pass filter + lift to Koopman coordinates z_t = Psi(LPF(H_t))
        z_t = self.psi_enc(self.lpf(h_prev))  # (B, d_K, Nz, H, W)

        # 2. Domain-mean regime weights rho_bar (B, K)
        rho_bar = rho.mean(dim=(2, 3, 4))  # (B, K)
        k_all = self._build_regime_generators()  # (K, d_K, d_K)
        k_rho = torch.einsum("bk,kij->bij", rho_bar, k_all)  # (B, d_K, d_K)
        b_rho = torch.einsum("bk,kif->bif", rho_bar, self.b_matrices)  # (B, d_K, n_forcing)

        # Convert dt to years so 10-y / 100-y horizons are numerically well-scaled
        dt_years = (dt_days.to(device=h_prev.device, dtype=torch.float32) / 365.25).reshape(bsz, 1, 1)

        # 3. Matrix exponential in FP32 for exact long-horizon stability (Eq. 13)
        with torch.amp.autocast(device_type=h_prev.device.type, enabled=False):
            k_fp32 = k_rho.float()
            propagator = torch.linalg.matrix_exp(dt_years * k_fp32)  # (B, d_K, d_K)

            z_flat = z_t.float().reshape(bsz, self.koopman_dim, -1)
            z_evolved = torch.bmm(propagator, z_flat).reshape(bsz, self.koopman_dim, nz, height, width)

            # Integrated forcing response scaled smoothly with dt
            u_drive = torch.bmm(b_rho.float(), forcing_summary.float().unsqueeze(-1)).squeeze(-1)  # (B, d_K)
            dt_drive = torch.log1p(dt_years.squeeze(-1).clamp_min(0.0))  # (B, 1)
            z_next = z_evolved + (u_drive * dt_drive).view(bsz, self.koopman_dim, 1, 1, 1)

            # Eigenvalues, stability loss Eq. (21), and diagnostic time scales Eq. (14)
            eigvals = torch.linalg.eigvals(k_fp32)  # complex64 (B, d_K)
            real_parts = eigvals.real
            stability_loss = F.relu(real_parts + self.stability_eps).pow(2).sum(dim=-1).mean()
            # Characteristic time scales in years (and days)
            tau_years = -1.0 / (real_parts.clamp_max(-1e-6) - 1e-6)
            tau_days = tau_years * 365.25
            # Spectral radius of propagator exp(dt * K)
            prop_eigs = torch.exp(dt_years.squeeze(-1) * eigvals)
            spectral_radius = prop_eigs.abs().max(dim=-1).values

        h_slow = self.psi_dec(z_next.to(h_fast.dtype))

        # 4. Horizon-dependent fusion gate g(dt)
        dt_vec = dt_days.to(device=h_fast.device, dtype=h_fast.dtype).reshape(bsz, 1)
        gate_in = torch.cat([torch.log1p(dt_vec.clamp_min(0.0)) / 6.0, torch.log1p(dt_vec.clamp_min(0.0) / 365.25)], dim=-1)
        gate = torch.sigmoid(self.fusion_gate(gate_in)).view(bsz, 1, 1, 1, 1)
        h_fused = (1.0 - gate) * h_fast + gate * h_slow

        return {
            "h_fused": h_fused,
            "z_next": z_next,
            "stability_loss": stability_loss,
            "eigvals": eigvals,
            "tau_years": tau_years,
            "tau_days": tau_days,
            "spectral_radius": spectral_radius,
            "fusion_gate": gate.squeeze(),
        }
