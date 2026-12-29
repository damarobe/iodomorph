"""Sequence and irregular-time-series neural baselines (Table I): GRU-D, Transformer, Neural CDE."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import NUM_FORCING, NUM_SPECIES


def _build_baseline_output(
    state_mean: torch.Tensor,
    log_sigma: torch.Tensor,
    aux_losses: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    nz = state_mean.shape[2]
    top_idx = 1 if nz > 1 else 0
    top_pred = state_mean[:, :, top_idx].sum(dim=1)  # (B, H, W)
    sigma = F.softplus(log_sigma).clamp(0.05, 3.0).expand_as(top_pred)
    return {
        "state_mean": state_mean,
        "state_particles": state_mean.unsqueeze(0),
        "topsoil_pred": top_pred,
        "topsoil_mu_log": torch.log(top_pred.clamp_min(1e-6)),
        "topsoil_sigma_log": sigma,
        "topsoil_nu": torch.full_like(top_pred, 15.0),
        "aux_losses": aux_losses or {},
    }


class GRUDCell(nn.Module):
    """Missingness-aware GRU-D cell (Che et al. 2018) with exponential gap decay."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.w_gamma_x = nn.Parameter(torch.ones(input_dim))
        self.b_gamma_x = nn.Parameter(torch.zeros(input_dim))
        self.w_gamma_h = nn.Linear(1, hidden_dim)
        self.gru_cell = nn.GRUCell(input_dim * 2, hidden_dim)
        self.register_buffer("empirical_mean", torch.zeros(input_dim))

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        h_prev: torch.Tensor,
        x_last: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Input decay gamma_x = exp(-max(0, W_x * delta + b_x))
        gamma_x = torch.exp(-F.relu(delta * self.w_gamma_x + self.b_gamma_x))
        x_hat = mask * x + (1.0 - mask) * (gamma_x * x_last + (1.0 - gamma_x) * self.empirical_mean)
        # Hidden state decay gamma_h
        gamma_h = torch.exp(-F.relu(self.w_gamma_h(delta)))
        h_decayed = gamma_h * h_prev
        h_new = self.gru_cell(torch.cat([x_hat, mask], dim=-1), h_decayed)
        x_last_new = mask * x + (1.0 - mask) * x_last
        return h_new, x_last_new


class GRUDBaseline(nn.Module):
    """2-layer GRU-D baseline (Table I: hidden=128, dropout=0.10, gap decay and masks)."""

    def __init__(
        self,
        n_species: int = NUM_SPECIES,
        n_forcing: int = NUM_FORCING,
        hidden_dim: int = 128,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.in_dim = n_species + n_forcing
        self.hidden_dim = hidden_dim
        self.cell1 = GRUDCell(self.in_dim, hidden_dim)
        self.cell2 = GRUDCell(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, n_species)
        self.log_sigma = nn.Parameter(torch.tensor(-1.2))

    def forward(
        self,
        state_t: torch.Tensor,
        forcing: torch.Tensor,
        volumes: torch.Tensor,
        dt_days: torch.Tensor | float,
        forcing_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        bsz, s_ch, nz, height, width = state_t.shape
        device = state_t.device
        dt = (
            torch.full((bsz,), float(dt_days), device=device)
            if not isinstance(dt_days, torch.Tensor)
            else dt_days.to(device=device, dtype=torch.float32).reshape(bsz)
        )
        f_mask = torch.ones_like(forcing) if forcing_mask is None else forcing_mask
        s_mask = torch.ones_like(state_t)

        # Treat each (H, W) column as a depth sequence of length Nz + 1 (depth + forecast step)
        x_seq = torch.cat([torch.log1p(state_t.clamp_min(0.0)), torch.tanh(forcing / 25.0)], dim=1)
        m_seq = torch.cat([s_mask, f_mask], dim=1)
        # (B*H*W, Nz, C)
        x_col = x_seq.permute(0, 3, 4, 2, 1).reshape(bsz * height * width, nz, self.in_dim)
        m_col = m_seq.permute(0, 3, 4, 2, 1).reshape(bsz * height * width, nz, self.in_dim)

        n_cols = bsz * height * width
        h1 = torch.zeros(n_cols, self.hidden_dim, device=device)
        h2 = torch.zeros(n_cols, self.hidden_dim, device=device)
        x_last1 = x_col[:, 0]
        x_last2 = torch.zeros(n_cols, self.hidden_dim, device=device)

        dt_col = torch.log1p(dt.clamp_min(0.0)).view(bsz, 1, 1).expand(bsz, height, width).reshape(n_cols, 1)
        ones_m2 = torch.ones(n_cols, self.hidden_dim, device=device)

        outs = []
        for z in range(nz):
            delta = dt_col if z == nz - 1 else torch.full((n_cols, 1), 0.1, device=device)
            h1, x_last1 = self.cell1(x_col[:, z], m_col[:, z], delta, h1, x_last1)
            h1_d = self.drop(h1)
            h2, x_last2 = self.cell2(h1_d, ones_m2, delta, h2, x_last2)
            outs.append(self.head(h2))

        delta_log = torch.stack(outs, dim=1).reshape(bsz, height, width, nz, s_ch).permute(0, 4, 3, 1, 2)
        state_next = state_t.clamp_min(1e-6) * torch.exp(2.0 * torch.tanh(delta_log))
        return _build_baseline_output(state_next, self.log_sigma)


class TransformerBaseline(nn.Module):
    """4-layer Transformer encoder baseline (Table I: d=128, 8 heads, patch/point tokens + time emb)."""

    def __init__(
        self,
        n_species: int = NUM_SPECIES,
        n_forcing: int = NUM_FORCING,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.in_proj = nn.Linear(n_species + n_forcing + 4, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.out_proj = nn.Linear(d_model, n_species)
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

        # Patch-tokenize if spatial grid is large so attention stays fast on CPU
        patch = 2 if (height >= 16 and width >= 16) else 1
        x_in = torch.cat([torch.log1p(state_t.clamp_min(0.0)), torch.tanh(forcing / 25.0)], dim=1)
        if patch > 1:
            x_tok = F.avg_pool3d(x_in, kernel_size=(1, patch, patch), stride=(1, patch, patch))
        else:
            x_tok = x_in

        _, c_in, nz_t, h_t, w_t = x_tok.shape
        zs = torch.linspace(0.0, 1.0, nz_t, device=device)
        ys = torch.linspace(-1.0, 1.0, h_t, device=device)
        xs = torch.linspace(-1.0, 1.0, w_t, device=device)
        zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing="ij")
        coords = torch.stack([xx, yy, zz], dim=0).unsqueeze(0).expand(bsz, -1, -1, -1, -1)
        dt_ch = (torch.log1p(dt.clamp_min(0.0)) / 5.0).view(bsz, 1, 1, 1, 1).expand(bsz, 1, nz_t, h_t, w_t)

        tokens = torch.cat([x_tok, coords, dt_ch], dim=1)
        tokens = tokens.permute(0, 2, 3, 4, 1).reshape(bsz, nz_t * h_t * w_t, c_in + 4)
        h = self.encoder(self.in_proj(tokens))
        out = self.out_proj(h).reshape(bsz, nz_t, h_t, w_t, s_ch).permute(0, 4, 1, 2, 3)
        if patch > 1:
            out = F.interpolate(out, size=(nz, height, width), mode="trilinear", align_corners=False)

        state_next = state_t.clamp_min(1e-6) * torch.exp(2.0 * torch.tanh(out))
        return _build_baseline_output(state_next, self.log_sigma)


class NeuralCDEBaseline(nn.Module):
    """Neural Controlled Differential Equation baseline (Table I: hidden=128, 2-layer vector field)."""

    def __init__(
        self,
        n_species: int = NUM_SPECIES,
        n_forcing: int = NUM_FORCING,
        hidden_dim: int = 128,
        n_steps: int = 4,
    ) -> None:
        super().__init__()
        self.ctrl_dim = n_forcing + 1  # forcing + time channel
        self.hidden_dim = hidden_dim
        self.n_steps = n_steps
        self.init_net = nn.Sequential(
            nn.Linear(n_species + n_forcing, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # 2-layer vector field f_theta(z) -> (hidden_dim, ctrl_dim)
        self.vf = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * self.ctrl_dim),
            nn.Tanh(),
        )
        self.readout = nn.Linear(hidden_dim, n_species)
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
        n_cells = bsz * nz * height * width
        x0 = torch.log1p(state_t.clamp_min(0.0)).permute(0, 2, 3, 4, 1).reshape(n_cells, s_ch)
        u0 = torch.tanh(forcing / 25.0).permute(0, 2, 3, 4, 1).reshape(n_cells, -1)
        dt_cell = (torch.log1p(dt.clamp_min(0.0)) / 5.0).view(bsz, 1, 1, 1, 1).expand(bsz, nz, height, width, 1).reshape(n_cells, 1)

        # Control path increment dX/ds over s in [0, 1]
        d_ctrl = torch.cat([u0 * 0.1, dt_cell], dim=-1) / float(self.n_steps)  # (N, ctrl_dim)
        z = self.init_net(torch.cat([x0, u0], dim=-1))

        # Heun integration of dz = f_theta(z) dX
        for _ in range(self.n_steps):
            f0 = self.vf(z).view(n_cells, self.hidden_dim, self.ctrl_dim)
            dz0 = torch.bmm(f0, d_ctrl.unsqueeze(-1)).squeeze(-1)
            f1 = self.vf(z + dz0).view(n_cells, self.hidden_dim, self.ctrl_dim)
            dz1 = torch.bmm(f1, d_ctrl.unsqueeze(-1)).squeeze(-1)
            z = z + 0.5 * (dz0 + dz1)

        delta_log = self.readout(z).reshape(bsz, nz, height, width, s_ch).permute(0, 4, 1, 2, 3)
        state_next = state_t.clamp_min(1e-6) * torch.exp(2.0 * torch.tanh(delta_log))
        return _build_baseline_output(state_next, self.log_sigma)
