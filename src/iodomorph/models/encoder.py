"""Multi-resolution evidence encoder (Sec. III.A, Eqs. 7-8).

Supports both gridded raster fields and irregular point observations (via density-
normalized Gaussian kernel splatting), producing:
- Local branch field H_0^L (B, d_local, Nz, H, W)
- Landscape branch field H_0^G (B, d_landscape, Nz, H_G, W_G)
- Information/confidence field a_0 (B, 1, Nz, H, W) in [0, 1]
with cross-scale FiLM modulation Eq. (8).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.schema import PointObservationBatch


class CoordinateTimeEncoding(nn.Module):
    """Feature map phi(r, z, t): Fourier spatial coords, log-depth, seasonal & elapsed time."""

    def __init__(self, n_fourier_freqs: int = 6) -> None:
        super().__init__()
        self.n_fourier_freqs = n_fourier_freqs
        # Register dyadic frequencies 2^k * pi
        freqs = (2.0 ** torch.arange(n_fourier_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)

    @property
    def out_dim(self) -> int:
        # 2D Fourier (x, y) -> 4 * F; log-depth + z -> 2; seasonal (sin, cos) + log(1+t) -> 3
        return 4 * self.n_fourier_freqs + 5

    def encode_grid(
        self,
        bsz: int,
        nz: int,
        height: int,
        width: int,
        z_coords: torch.Tensor | None,
        t_days: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return (B, out_dim, Nz, H, W) coordinate-time features."""
        xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=torch.float32)
        ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # (H, W)

        # Fourier spatial coordinates
        xf = xx.unsqueeze(0) * self.freqs.view(-1, 1, 1)  # (F, H, W)
        yf = yy.unsqueeze(0) * self.freqs.view(-1, 1, 1)
        spatial = torch.cat([torch.sin(xf), torch.cos(xf), torch.sin(yf), torch.cos(yf)], dim=0)  # (4F, H, W)
        spatial = spatial.unsqueeze(0).unsqueeze(2).expand(bsz, -1, nz, -1, -1)

        # Logarithmic depth features
        if z_coords is None:
            z = torch.linspace(0.0, 1.0, nz, device=device, dtype=torch.float32)
        else:
            z = z_coords.to(device=device, dtype=torch.float32)
            if z.ndim == 2:
                z = z[0]
        log_z = torch.log1p(z.clamp_min(0.0))
        z_feat = torch.stack([z, log_z], dim=0).view(1, 2, nz, 1, 1).expand(bsz, -1, -1, height, width)

        # Seasonal harmonics + elapsed-time log feature
        t = t_days.to(device=device, dtype=torch.float32).reshape(bsz)
        phase = 2.0 * math.pi * (t / 365.25)
        t_feat = torch.stack(
            [torch.sin(phase), torch.cos(phase), torch.log1p(t.clamp_min(0.0)) / 10.0], dim=1
        ).view(bsz, 3, 1, 1, 1).expand(-1, -1, nz, height, width)

        return torch.cat([spatial, z_feat, t_feat], dim=1).to(dtype)

    def encode_points(self, coords: torch.Tensor) -> torch.Tensor:
        """Encode irregular point coords (B, N, 4) = [x_norm, y_norm, z_m, t_days] -> (B, N, out_dim)."""
        x = coords[..., 0:1]
        y = coords[..., 1:2]
        z = coords[..., 2:3]
        t = coords[..., 3:4]
        freqs = self.freqs.view(1, 1, -1)
        xf = x * freqs
        yf = y * freqs
        phase = 2.0 * math.pi * (t / 365.25)
        return torch.cat(
            [
                torch.sin(xf),
                torch.cos(xf),
                torch.sin(yf),
                torch.cos(yf),
                z,
                torch.log1p(z.clamp_min(0.0)),
                torch.sin(phase),
                torch.cos(phase),
                torch.log1p(t.clamp_min(0.0)) / 10.0,
            ],
            dim=-1,
        )


class MultiResolutionEvidenceEncoder(nn.Module):
    """Multi-resolution evidence encoder with source embeddings, point splatting, and FiLM."""

    def __init__(
        self,
        n_species: int = 5,
        n_forcing: int = 13,
        d_local: int = 128,
        d_landscape: int = 96,
        n_sources: int = 6,
        n_fourier_freqs: int = 6,
        point_value_dim: int = 5,
        point_quality_dim: int = 2,
    ) -> None:
        super().__init__()
        self.d_local = d_local
        self.d_landscape = d_landscape
        self.coord_enc = CoordinateTimeEncoding(n_fourier_freqs=n_fourier_freqs)

        # Source-specific embeddings for Eq. (7)
        self.source_emb = nn.Embedding(n_sources, 16)

        # Gridded raster + forcing + masks + coordinate encoder
        in_ch = n_species + n_forcing + n_forcing + 1 + self.coord_enc.out_dim + 16
        self.local_stem = nn.Sequential(
            nn.Conv3d(in_ch, d_local, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(d_local, d_local, kernel_size=1),
        )

        # Landscape branch (coarser spatial patch embedding, preserving depth)
        self.landscape_stem = nn.Sequential(
            nn.Conv3d(in_ch, d_landscape, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.GELU(),
            nn.Conv3d(d_landscape, d_landscape, kernel_size=3, padding=1),
        )

        # Irregular point observation encoder E_{d_n} (Eq. 7)
        pt_in = point_value_dim * 2 + point_quality_dim + self.coord_enc.out_dim + 16
        self.point_encoder = nn.Sequential(
            nn.Linear(pt_in, d_local),
            nn.GELU(),
            nn.Linear(d_local, d_local),
        )
        self.splat_log_sigma = nn.Parameter(torch.tensor(math.log(0.18)))

        # Cross-scale FiLM modulation Eq. (8): H_0^L = gamma(H_0^G) * H_0^L + beta(H_0^G)
        self.film_gamma = nn.Conv3d(d_landscape, d_local, kernel_size=1)
        self.film_beta = nn.Conv3d(d_landscape, d_local, kernel_size=1)
        # Initialize close to identity modulation
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.ones_(self.film_gamma.bias)
        nn.init.zeros_(self.film_beta.weight)
        nn.init.zeros_(self.film_beta.bias)

    def _splat_points(
        self,
        points: PointObservationBatch,
        nz: int,
        height: int,
        width: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Kernel splatting of irregular point embeddings onto (B, d_local, Nz, H, W)."""
        bsz, n_pts, _ = points.coords.shape
        phi = self.coord_enc.encode_points(points.coords.to(device))
        s_emb = self.source_emb(points.source_id.to(device).clamp(0, self.source_emb.num_embeddings - 1))
        pt_in = torch.cat(
            [
                points.values.to(device),
                points.obs_mask.to(device),
                points.quality.to(device),
                phi,
                s_emb,
            ],
            dim=-1,
        )
        e_n = self.point_encoder(pt_in)  # (B, N_pts, d_local)
        valid = points.valid_point.to(device=device, dtype=e_n.dtype).unsqueeze(-1)  # (B, N_pts, 1)
        e_n = e_n * valid

        # Grid coordinates in [-1, 1] x [-1, 1] x [0, 1]
        ys = torch.linspace(-1.0, 1.0, height, device=device)
        xs = torch.linspace(-1.0, 1.0, width, device=device)
        zs = torch.linspace(0.0, 1.0, nz, device=device)
        zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing="ij")
        grid_pts = torch.stack([xx, yy, zz], dim=-1).reshape(1, -1, 3)  # (1, M_grid, 3)

        pt_xyz = points.coords[..., :3].to(device)  # (B, N_pts, 3)
        diff = grid_pts.unsqueeze(2) - pt_xyz.unsqueeze(1)  # (B, M_grid, N_pts, 3)
        dist2 = (diff * diff).sum(dim=-1)  # (B, M_grid, N_pts)
        sigma = torch.exp(self.splat_log_sigma).clamp(0.05, 1.0)
        weights = torch.exp(-0.5 * dist2 / (sigma * sigma)) * points.valid_point.to(device=device, dtype=dist2.dtype).unsqueeze(1)

        density = weights.sum(dim=-1, keepdim=True)  # (B, M_grid, 1)
        norm_weights = weights / (density + 1e-6)
        splatted = torch.bmm(norm_weights, e_n)  # (B, M_grid, d_local)
        splatted = splatted.transpose(1, 2).reshape(bsz, self.d_local, nz, height, width)

        # Information field a_0 in [0, 1] via saturating observation density
        a_pts = (1.0 - torch.exp(-density)).transpose(1, 2).reshape(bsz, 1, nz, height, width)
        return splatted, a_pts

    def forward(
        self,
        state_obs: torch.Tensor,
        forcing: torch.Tensor,
        forcing_mask: torch.Tensor | None = None,
        obs_info_field: torch.Tensor | None = None,
        source_id: torch.Tensor | None = None,
        z_coords: torch.Tensor | None = None,
        t_days: torch.Tensor | None = None,
        points: PointObservationBatch | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode gridded + optional irregular observations into (H_0^L, H_0^G, a_0)."""
        bsz, _, nz, height, width = state_obs.shape
        device, dtype = state_obs.device, state_obs.dtype

        f_mask = torch.ones_like(forcing) if forcing_mask is None else forcing_mask.to(dtype)
        a_0 = torch.ones((bsz, 1, nz, height, width), device=device, dtype=dtype) if obs_info_field is None else obs_info_field.to(dtype)
        t_vec = torch.zeros(bsz, device=device) if t_days is None else t_days
        if source_id is None:
            s_idx = torch.zeros(bsz, dtype=torch.long, device=device)
        else:
            s_idx = source_id.to(device=device, dtype=torch.long).reshape(bsz)
        s_feat = self.source_emb(s_idx.clamp(0, self.source_emb.num_embeddings - 1))
        s_feat = s_feat.view(bsz, -1, 1, 1, 1).expand(-1, -1, nz, height, width).to(dtype)

        phi = self.coord_enc.encode_grid(bsz, nz, height, width, z_coords, t_vec, device, dtype)
        # Mask missing forcing values to 0 and compress dynamic range (Eh~250 vs D_wet~0.001) smoothly
        masked_forcing = torch.arcsinh((forcing * f_mask) / 5.0)
        # Log1p-compress iodine state for numerical stability across orders of magnitude
        x_in = torch.log1p(state_obs.clamp_min(0.0))

        feat_in = torch.cat([x_in, masked_forcing, f_mask, a_0, phi, s_feat], dim=1)
        h_local = self.local_stem(feat_in)

        # Landscape stem: if grid is very small (e.g. 1x1 or 2x2), avoid collapsing to 0
        if height >= 2 and width >= 2:
            h_land = self.landscape_stem(feat_in)
        else:
            h_land = F.gelu(F.conv3d(feat_in, self.landscape_stem[0].weight[:, :, :, 1:2, 1:2], self.landscape_stem[0].bias))
            h_land = self.landscape_stem[2](h_land)

        if points is not None:
            splatted, a_pts = self._splat_points(points, nz, height, width, device)
            h_local = h_local + splatted
            a_0 = torch.clamp(a_0 + a_pts - a_0 * a_pts, 0.0, 1.0)

        # Cross-scale FiLM modulation Eq. (8)
        h_land_up = F.interpolate(h_land, size=(nz, height, width), mode="trilinear", align_corners=False)
        gamma = self.film_gamma(h_land_up)
        beta = self.film_beta(h_land_up)
        h_local = gamma * h_local + beta

        return h_local, h_land, a_0
