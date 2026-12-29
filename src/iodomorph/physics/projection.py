"""Differentiable finite-volume conservative water-filling projection (Sec. III.J).

Solves Eq. (25) in FP64/FP32 for exact non-negativity and inventory closure:
    X* = argmin_{X >= 0, a^T X = B_target} sum_i w_i (X_i - X_tilde_i)^2
with an exact implicit-function-theorem (IFT) backward pass.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _WeightedWaterFillingFn(torch.autograd.Function):
    """Exact O(N log N) weighted simplex / water-filling projection with IFT backward."""

    @staticmethod
    def forward(
        ctx,
        x_tilde: torch.Tensor,
        a: torch.Tensor,
        w: torch.Tensor,
        b_target: torch.Tensor,
    ) -> torch.Tensor:
        """Project each row of x_tilde (B, N) onto {x >= 0 : sum_i a_i x_i = b_target}."""
        orig_dtype = x_tilde.dtype
        # Solve in float64 for guaranteed <1e-7 (actually ~1e-14) relative closure error
        xt = x_tilde.detach().to(torch.float64)
        a64 = a.detach().to(torch.float64).clamp_min(1e-12)
        w64 = w.detach().to(torch.float64).clamp_min(1e-12)
        b64 = b_target.detach().to(torch.float64).clamp_min(0.0)

        bsz, n_elem = xt.shape
        s = a64 / w64  # step sensitivity per coordinate: larger w => smaller correction
        p = a64 * s    # a^2 / w > 0
        beta = -xt / s

        # Sort breakpoints ascending
        beta_sorted, sort_idx = torch.sort(beta, dim=-1)
        a_sorted = torch.gather(a64, -1, sort_idx)
        xt_sorted = torch.gather(xt, -1, sort_idx)
        p_sorted = torch.gather(p, -1, sort_idx)

        c_cum = torch.cumsum(a_sorted * xt_sorted, dim=-1)
        p_cum = torch.cumsum(p_sorted, dim=-1)

        # Value of f(nu) = sum_{j<=k} a_j (xt_j + nu * s_j) at each breakpoint nu = beta_(k)
        f_at_beta = c_cum + beta_sorted * p_cum

        # Number of breakpoints strictly below target inventory (minimum 1)
        k_count = (f_at_beta < b64.unsqueeze(-1)).sum(dim=-1).clamp(min=1, max=n_elem)
        idx = (k_count - 1).unsqueeze(-1)

        c_star = torch.gather(c_cum, -1, idx).squeeze(-1)
        p_star = torch.gather(p_cum, -1, idx).squeeze(-1).clamp_min(1e-30)

        nu_star = (b64 - c_star) / p_star
        x_star = torch.clamp(xt + nu_star.unsqueeze(-1) * s, min=0.0)

        # Zero target inventory => identically zero state
        zero_mask = (b64 <= 0.0).unsqueeze(-1)
        x_star = torch.where(zero_mask, torch.zeros_like(x_star), x_star)

        active = (xt + nu_star.unsqueeze(-1) * s > 0.0) & (~zero_mask)

        ctx.save_for_backward(a64, w64, nu_star, x_star, active)
        ctx.orig_dtype = orig_dtype
        return x_star.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        a64, w64, nu_star, x_star, active = ctx.saved_tensors
        orig_dtype = ctx.orig_dtype

        g = grad_output.to(torch.float64)
        act = active.to(torch.float64)
        s = a64 / w64
        p = a64 * s

        z_denom = (act * p).sum(dim=-1, keepdim=True).clamp_min(1e-30)
        grad_b = (act * g * s).sum(dim=-1, keepdim=True) / z_denom

        common = act * (g - a64 * grad_b)
        grad_x = common
        grad_w = -nu_star.unsqueeze(-1) * (a64 / (w64 * w64)) * common
        # Exact IFT gradient wrt a: g_k*(nu*/w_k) - grad_b*(x_k* + nu* * a_k/w_k)
        grad_a = act * (
            (nu_star.unsqueeze(-1) / w64) * g
            - grad_b * (x_star + nu_star.unsqueeze(-1) * s)
        )

        return (
            grad_x.to(orig_dtype),
            grad_a.to(orig_dtype),
            grad_w.to(orig_dtype),
            grad_b.squeeze(-1).to(orig_dtype),
        )


def water_filling_projection(
    x_tilde: torch.Tensor,
    volumes: torch.Tensor,
    weights: torch.Tensor,
    target_inventory: torch.Tensor,
) -> torch.Tensor:
    """Apply weighted non-negative conservative projection in FP32 (Eq. 25).

    Args:
        x_tilde: Unconstrained proposal of shape (B, S, Nz, H, W) or (B, ...).
        volumes: Cell volumes broadcastable to x_tilde.
        weights: Positive confidence weights broadcastable to x_tilde.
            Higher weight penalizes deviation more, so directly measured cells
            absorb less correction than poorly constrained cells.
        target_inventory: Target total inventory B_target of shape (B,).

    Returns:
        Projected non-negative field X* with exact total inventory B_target.
    """
    orig_shape = x_tilde.shape
    bsz = orig_shape[0]
    x_fp32 = x_tilde.float().reshape(bsz, -1)
    v_fp32 = torch.broadcast_to(volumes.float(), orig_shape).reshape(bsz, -1)
    w_fp32 = torch.broadcast_to(weights.float(), orig_shape).reshape(bsz, -1)
    b_fp32 = target_inventory.float().reshape(bsz)
    out = _WeightedWaterFillingFn.apply(x_fp32, v_fp32, w_fp32, b_fp32)
    return out.reshape(orig_shape)


def compute_inventory(x: torch.Tensor, volumes: torch.Tensor) -> torch.Tensor:
    """Compute total iodine inventory B_t = sum_j V_j sum_s X_{j,s,t} (Eq. 4) in FP32."""
    bsz = x.shape[0]
    v = torch.broadcast_to(volumes.float(), x.shape)
    return (x.float() * v).reshape(bsz, -1).sum(dim=-1)


def compute_pci(
    x_projected: torch.Tensor,
    x_tilde: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute Projection-Correction Index (Eq. 26): ||X* - X_tilde||_1 / (||X*||_1 + eps)."""
    bsz = x_projected.shape[0]
    diff = (x_projected.float() - x_tilde.float()).abs().reshape(bsz, -1).sum(dim=-1)
    denom = x_projected.float().abs().reshape(bsz, -1).sum(dim=-1) + eps
    return diff / denom


def compute_mce(
    b_prev: torch.Tensor,
    b_proposed: torch.Tensor,
    deposition: torch.Tensor,
    weathering: torch.Tensor,
    leaching: torch.Tensor,
    volatilization: torch.Tensor,
    lateral_export: torch.Tensor,
    decay_loss: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute pre-projection Mass-Closure Error MCE (%) (Eq. 29)."""
    r_loss = torch.zeros_like(b_prev, dtype=torch.float32) if decay_loss is None else decay_loss.float()
    delta_b = b_proposed.float() - b_prev.float()
    d = deposition.float()
    w = weathering.float()
    l = leaching.float()
    v = volatilization.float()
    e = lateral_export.float()
    num = (delta_b - d - w + l + v + e + r_loss).abs()
    denom = d.abs() + w.abs() + l.abs() + v.abs() + e.abs() + r_loss.abs() + eps
    return 100.0 * num / denom


class ConservativeProjection(nn.Module):
    """Differentiable finite-volume projection module (Sec. III.J)."""

    def __init__(
        self,
        min_weight: float = 0.25,
        confidence_scale: float = 4.0,
        tol: float = 1e-7,
    ) -> None:
        super().__init__()
        self.min_weight = min_weight
        self.confidence_scale = confidence_scale
        self.tol = tol

    def forward(
        self,
        x_tilde: torch.Tensor,
        volumes: torch.Tensor,
        target_inventory: torch.Tensor,
        confidence_field: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project proposal X_tilde onto C = {X >= 0 : a^T X = B_target}.

        Returns:
            x_star: Projected field in FP32.
            pci: Per-batch Projection-Correction Index (Eq. 26).
        """
        # Force FP32 even under AMP autocast (Sec. IV.C)
        with torch.amp.autocast(device_type=x_tilde.device.type, enabled=False):
            x32 = x_tilde.float()
            v32 = volumes.float()
            b32 = target_inventory.float().clamp_min(0.0)
            if confidence_field is None:
                weights = torch.ones_like(x32)
            else:
                conf = torch.broadcast_to(confidence_field.float().clamp(0.0, 1.0), x32.shape)
                # Larger weight on high-confidence cells => smaller projection shift
                weights = self.min_weight + self.confidence_scale * conf
            x_star = water_filling_projection(x32, v32, weights, b32)
            pci = compute_pci(x_star, x32)
        return x_star, pci
