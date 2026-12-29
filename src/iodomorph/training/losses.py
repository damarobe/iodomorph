"""Composite training objective (Sec. III.L, Eq. 20) with missing-modality masking."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..config import LossWeights
from ..data.schema import FieldSample
from ..models.decoders import SupportAwareProbabilisticDecoders
from ..models.iodomorph import IodoMORPHOutput


def jsd_torch(p_true: torch.Tensor, p_pred: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Differentiable Jensen-Shannon divergence along dim=1 (species axis)."""
    p = p_true.clamp_min(eps)
    p = p / p.sum(dim=1, keepdim=True)
    q = p_pred.clamp_min(eps)
    q = q / q.sum(dim=1, keepdim=True)
    m = 0.5 * (p + q)
    kl_pm = (p * (torch.log(p) - torch.log(m))).sum(dim=1)
    kl_qm = (q * (torch.log(q) - torch.log(m))).sum(dim=1)
    return 0.5 * (kl_pm + kl_qm)


def compute_iodomorph_loss(
    output: IodoMORPHOutput,
    sample: FieldSample,
    weights: LossWeights | None = None,
    compute_cal_loss: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Evaluate Eq. (20) composite loss. Absent data modalities contribute zero (no pseudo-labels)."""
    w = weights or LossWeights()
    device = output.state_mean.device
    zero = torch.tensor(0.0, device=device, dtype=torch.float32)

    # 1. L_obs: Support-aware NLL (Student-t in log space + left-censored BDL)
    l_obs = zero
    if sample.total_i_target is not None:
        tgt = sample.total_i_target.to(device).unsqueeze(0)
        mask = sample.total_i_mask.to(device).unsqueeze(0) if sample.total_i_mask is not None else None
        cens = sample.total_i_censored.to(device).unsqueeze(0) if sample.total_i_censored is not None else None
        l_obs = SupportAwareProbabilisticDecoders.concentration_nll(
            target=tgt,
            mu_log=output.topsoil_decoded["mu_log"],
            sigma_log=output.topsoil_decoded["sigma_log"],
            nu=output.topsoil_decoded["nu"],
            mask=mask,
            is_censored=cens,
        )
        # Also include profile NLL if full 3D target exists
        if sample.state_next is not None:
            prof_tgt = sample.state_next.to(device).unsqueeze(0).sum(dim=1)
            l_obs = l_obs + 0.5 * SupportAwareProbabilisticDecoders.concentration_nll(
                target=prof_tgt,
                mu_log=output.profile_decoded["mu_log"],
                sigma_log=output.profile_decoded["sigma_log"],
                nu=output.profile_decoded["nu"],
            )

    # 2. L_op: Dense synthetic field transition supervision
    l_op = zero
    if sample.state_next is not None:
        sn = sample.state_next.to(device).unsqueeze(0)
        l_op = F.smooth_l1_loss(
            torch.log1p(output.state_mean.clamp_min(0.0)),
            torch.log1p(sn.clamp_min(0.0)),
        ) + 0.25 * F.smooth_l1_loss(
            torch.log1p(output.state_proposed_mean.clamp_min(0.0)),
            torch.log1p(sn.clamp_min(0.0)),
        )

    # 3. L_spec: Species fractions divergence strictly where species_mask > 0
    l_spec = zero
    if sample.species_target is not None and sample.species_mask is not None:
        sp_mask = sample.species_mask.to(device).unsqueeze(0)  # (1, 1, Nz, H, W)
        if float(sp_mask.sum().item()) > 0.0:
            sp_tgt = sample.species_target.to(device).unsqueeze(0)
            jsd_map = jsd_torch(sp_tgt, output.species_fractions_mean).unsqueeze(1)
            l_spec = (jsd_map * sp_mask).sum() / sp_mask.sum().clamp_min(1.0)

    # 4. L_cons: Pre-projection mass balance + optional boundary-flux supervision
    l_cons = output.aux_losses.get("cons", zero).float()
    flux_terms = []
    for key, attr in (
        ("deposition", "deposition_target"),
        ("leaching", "leaching_target"),
        ("volatilization", "volatilization_target"),
        ("lateral_export", "lateral_export_target"),
    ):
        val = getattr(sample, attr, None)
        if val is not None and key in output.boundary_fluxes:
            tgt_f = torch.tensor([float(val)], device=device, dtype=torch.float32)
            pred_f = output.boundary_fluxes[key].float()
            flux_terms.append(F.smooth_l1_loss(torch.log1p(pred_f.clamp_min(0.0)), torch.log1p(tgt_f.clamp_min(0.0))))
    if flux_terms:
        l_cons = l_cons + 0.25 * torch.stack(flux_terms).mean()

    # 5. L_iso: Log-normal NLL on 129I/127I ratio + 129I field consistency
    l_iso = zero
    if output.isotope_output is not None and sample.isotope_ratio_target is not None:
        log_tgt = torch.log(torch.tensor([max(sample.isotope_ratio_target, 1e-15)], device=device, dtype=torch.float32))
        log_mu = output.isotope_output["log_ratio_mean"]
        log_std = output.isotope_output["log_ratio_std"].clamp_min(1e-3)
        l_iso = 0.5 * (((log_tgt - log_mu) / log_std) ** 2 + 2.0 * torch.log(log_std) + math.log(2.0 * math.pi)).mean()
        if sample.state_next_129 is not None:
            s129_tgt = sample.state_next_129.to(device).unsqueeze(0)
            s129_pred = output.isotope_output["state_129_mean"]
            scale = s129_tgt.amax().clamp_min(1e-12)
            l_iso = l_iso + F.smooth_l1_loss(s129_pred / scale, s129_tgt / scale)

    # 6. Auxiliary structural terms: FM, router reg + diag-dom, Koopman stability
    l_fm = output.aux_losses.get("fm", zero).float()
    l_reg = output.aux_losses.get("reg", zero).float()
    l_diag = output.aux_losses.get("diag_dom", zero).float()
    l_k = output.aux_losses.get("koopman", zero).float()

    # 7. L_cal: Calibration loss (computed ONLY on calibration subset, never on test region)
    l_cal = zero
    if compute_cal_loss and sample.total_i_target is not None:
        y_log = torch.log(sample.total_i_target.to(device).unsqueeze(0).clamp_min(1e-6))
        mu = output.topsoil_decoded["mu_log"]
        sig = output.topsoil_decoded["sigma_log"].clamp_min(1e-4)
        z2 = ((y_log - mu) / sig).pow(2)
        if sample.total_i_mask is not None:
            m = sample.total_i_mask.to(device).unsqueeze(0)
            mean_z2 = (z2 * m).sum() / m.sum().clamp_min(1.0)
        else:
            mean_z2 = z2.mean()
        # Match expected normalized squared error E[z^2] -> 1.0 (sharpness subject to calibration)
        l_cal = (mean_z2 - 1.0).pow(2)

    total = (
        w.obs * l_obs
        + w.fm * l_fm
        + w.op * l_op
        + w.spec * l_spec
        + w.cons * l_cons
        + w.iso * l_iso
        + w.reg * l_reg
        + w.diag_dom * l_diag
        + w.koopman * l_k
        + w.cal * l_cal
    )

    breakdown = {
        "total": float(total.detach().item()),
        "obs": float(l_obs.detach().item()),
        "fm": float(l_fm.detach().item()),
        "op": float(l_op.detach().item()),
        "spec": float(l_spec.detach().item()),
        "cons": float(l_cons.detach().item()),
        "iso": float(l_iso.detach().item()),
        "reg": float(l_reg.detach().item()),
        "koopman": float(l_k.detach().item()),
        "cal": float(l_cal.detach().item()),
    }
    return total, breakdown


def compute_baseline_loss(
    out: dict[str, torch.Tensor],
    sample: FieldSample,
) -> torch.Tensor:
    """Loss for neural baselines (identical target transforms and log-Student-t NLL)."""
    device = out["state_mean"].device
    loss = torch.tensor(0.0, device=device, dtype=torch.float32)

    if sample.state_next is not None:
        sn = sample.state_next.to(device).unsqueeze(0)
        loss = loss + F.smooth_l1_loss(
            torch.log1p(out["state_mean"].clamp_min(0.0)),
            torch.log1p(sn.clamp_min(0.0)),
        )
    if sample.total_i_target is not None:
        tgt = sample.total_i_target.to(device).unsqueeze(0)
        mask = sample.total_i_mask.to(device).unsqueeze(0) if sample.total_i_mask is not None else None
        cens = sample.total_i_censored.to(device).unsqueeze(0) if sample.total_i_censored is not None else None
        loss = loss + 0.5 * SupportAwareProbabilisticDecoders.concentration_nll(
            target=tgt,
            mu_log=out["topsoil_mu_log"],
            sigma_log=out["topsoil_sigma_log"],
            nu=out["topsoil_nu"],
            mask=mask,
            is_censored=cens,
        )
    for aux_name, aux_val in out.get("aux_losses", {}).items():
        w_aux = 2.0 if aux_name == "cons" else 0.1
        loss = loss + w_aux * aux_val.float()
    return loss
