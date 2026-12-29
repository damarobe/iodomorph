"""Directional hydrological transport attention (Sec. III.E, Eq. 15)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import FORCING_INDEX


class DirectionalHydrologicalAttention(nn.Module):
    """Local 3D neighborhood attention with regime-conditioned physical directional biases.

    Eq. (15):
        alpha_ij = softmax_j( q_i^T k_j / sqrt(d)
                              + b_z * Delta z_ij
                              + b_q * Q_ij
                              + b_h * grad h_ij
                              + b_r * R_ij )

    Neighborhood N(i) is strictly local in physical coordinates:
        [self, up (z-1), down (z+1), north (y-1), south (y+1), west (x-1), east (x+1)]
    preventing physically meaningless teleportation while letting long-range landscape
    effects enter via the spectral branch.
    """

    def __init__(
        self,
        d_local: int = 128,
        n_heads: int = 4,
        n_regimes: int = 5,
    ) -> None:
        super().__init__()
        self.d_local = d_local
        self.n_heads = n_heads
        if d_local % n_heads != 0:
            raise ValueError(f"d_local ({d_local}) must be divisible by n_heads ({n_heads})")
        self.d_head = d_local // n_heads

        self.q_proj = nn.Conv3d(d_local, d_local, kernel_size=1)
        self.k_proj = nn.Conv3d(d_local, d_local, kernel_size=1)
        self.v_proj = nn.Conv3d(d_local, d_local, kernel_size=1)
        self.out_proj = nn.Conv3d(d_local, d_local, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=min(8, d_local), num_channels=d_local)

        # Regime-conditioned bias coefficients (b_z, b_q, b_h, b_r) per head
        self.bias_net = nn.Sequential(
            nn.Conv3d(n_regimes, 32, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(32, n_heads * 4, kernel_size=1),
        )

    @staticmethod
    def _gather_7_neighbors(x: torch.Tensor) -> torch.Tensor:
        """Gather 7-point 3D stencil [self, z-1, z+1, y-1, y+1, x-1, x+1] -> (B, 7, C, Nz, H, W)."""
        # Pad order for 5D tensor: (w_left, w_right, h_top, h_bot, z_front, z_back)
        xp = F.pad(x, (1, 1, 1, 1, 1, 1), mode="replicate")
        nz, h, w = x.shape[2], x.shape[3], x.shape[4]
        nbrs = [
            xp[:, :, 1 : 1 + nz, 1 : 1 + h, 1 : 1 + w],  # 0: self
            xp[:, :, 0:nz, 1 : 1 + h, 1 : 1 + w],        # 1: up (z-1)
            xp[:, :, 2 : 2 + nz, 1 : 1 + h, 1 : 1 + w],  # 2: down (z+1)
            xp[:, :, 1 : 1 + nz, 0:h, 1 : 1 + w],        # 3: north (y-1)
            xp[:, :, 1 : 1 + nz, 2 : 2 + h, 1 : 1 + w],  # 4: south (y+1)
            xp[:, :, 1 : 1 + nz, 1 : 1 + h, 0:w],        # 5: west (x-1)
            xp[:, :, 1 : 1 + nz, 1 : 1 + h, 2 : 2 + w],  # 6: east (x+1)
        ]
        return torch.stack(nbrs, dim=1)

    def forward(
        self,
        h: torch.Tensor,
        rho: torch.Tensor,
        forcing: torch.Tensor,
        topo_grad: torch.Tensor | None = None,
        z_coords: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, ch, nz, height, width = h.shape
        device, dtype = h.device, h.dtype

        q = self.q_proj(h).view(bsz, self.n_heads, self.d_head, nz, height, width)
        k_nb = self._gather_7_neighbors(self.k_proj(h)).view(bsz, 7, self.n_heads, self.d_head, nz, height, width)
        v_nb = self._gather_7_neighbors(self.v_proj(h)).view(bsz, 7, self.n_heads, self.d_head, nz, height, width)

        # Content attention logits: (B, 7, heads, Nz, H, W)
        logits = (q.unsqueeze(1) * k_nb).sum(dim=3) / math.sqrt(self.d_head)

        # Build physical directional features for the 7 stencil directions: (B, 7, Nz, H, W)
        if z_coords is None:
            z_1d = torch.linspace(0.0, 1.0, nz, device=device, dtype=dtype)
        else:
            z_1d = z_coords.to(device=device, dtype=dtype)
            if z_1d.ndim == 2:
                z_1d = z_1d[0]
        z_grid = z_1d.view(1, 1, nz, 1, 1).expand(bsz, 1, nz, height, width)
        z_nb = self._gather_7_neighbors(z_grid).squeeze(2)  # (B, 7, Nz, H, W)
        delta_z = z_nb - z_grid  # positive for deeper neighbor (z+1), negative for shallower (z-1)

        # Signed water flux Q_ij: positive into cell from upstream (up/z-1 for infiltration)
        q_water = forcing[:, FORCING_INDEX["Q"] : FORCING_INDEX["Q"] + 1].to(dtype)  # (B, 1, Nz, H, W)
        q_signed = torch.zeros((bsz, 7, nz, height, width), device=device, dtype=dtype)
        q_signed[:, 1] = q_water.squeeze(1)   # water arriving from shallower cell (z-1 -> z)
        q_signed[:, 2] = -q_water.squeeze(1)  # opposite to downward infiltration

        # Hydraulic / topographic gradient grad h_ij along lateral neighbors
        grad_h = torch.zeros((bsz, 7, nz, height, width), device=device, dtype=dtype)
        if topo_grad is not None:
            gx = topo_grad[:, 0:1].to(dtype).unsqueeze(2).expand(bsz, 1, nz, height, width).squeeze(1)
            gy = topo_grad[:, 1:2].to(dtype).unsqueeze(2).expand(bsz, 1, nz, height, width).squeeze(1)
            grad_h[:, 3] = gy   # north -> south
            grad_h[:, 4] = -gy  # south -> north
            grad_h[:, 5] = gx   # west -> east
            grad_h[:, 6] = -gx  # east -> west
            q_signed[:, 5] = q_water.squeeze(1) * gx
            q_signed[:, 6] = -q_water.squeeze(1) * gx
            q_signed[:, 3] = q_water.squeeze(1) * gy
            q_signed[:, 4] = -q_water.squeeze(1) * gy

        # Root uptake direction R_ij: upward transport from deeper rooting zone to surface/canopy
        r_dir = torch.zeros((bsz, 7, nz, height, width), device=device, dtype=dtype)
        r_dir[:, 2] = 1.0   # receiving from deeper soil neighbor (root uptake upward)
        r_dir[:, 1] = -0.3

        # Regime-conditioned bias coefficients: (B, heads, 4, Nz, H, W)
        b_all = self.bias_net(rho.to(dtype)).view(bsz, self.n_heads, 4, nz, height, width)
        b_z = b_all[:, :, 0].unsqueeze(1)  # (B, 1, heads, Nz, H, W)
        b_q = b_all[:, :, 1].unsqueeze(1)
        b_h = b_all[:, :, 2].unsqueeze(1)
        b_r = b_all[:, :, 3].unsqueeze(1)

        phys_bias = (
            b_z * delta_z.unsqueeze(2)
            + b_q * torch.tanh(q_signed / 5.0).unsqueeze(2)
            + b_h * torch.tanh(grad_h).unsqueeze(2)
            + b_r * r_dir.unsqueeze(2)
        )

        attn = F.softmax(logits + phys_bias, dim=1)  # (B, 7, heads, Nz, H, W)
        agg = (attn.unsqueeze(3) * v_nb).sum(dim=1).reshape(bsz, ch, nz, height, width)
        out = self.norm(self.out_proj(agg))
        return h + out
