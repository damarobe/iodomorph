"""Experiment runners for Tasks T1-T5, Table VI ablations, Table VII robustness, and sensitivity sweeps."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch

from ..baselines.factory import build_baseline
from ..baselines.tabular_xgb import XGBoostIodineBaseline
from ..config import IodoMORPHConfig, TrainConfig
from ..constants import FORCING_INDEX
from ..data.schema import FieldSample
from ..data.synthetic import SyntheticBenchmarkSuite, build_synthetic_suite
from ..models.iodomorph import IodoMORPH
from ..physics.projection import compute_inventory
from ..physics.simulator import coarsen_field_conservative, refine_field_conservative
from ..training.trainer import IodoMORPHTrainer, forward_sample_iodomorph, train_neural_baseline
from .metrics import (
    crps_ensemble,
    depth_emd,
    isotope_direction_consistency,
    jsd_species,
    log_isotope_ratio_mae,
    mae,
    nmae,
    non_negative_rate,
    picp_and_mpiw,
    profile_integral_bias,
    r2_score,
    rmse,
    semivariogram_error,
    ssim_2d,
    student_t_nll_np,
    tau_relative_error_pct,
    wet_pulse_lag_error,
    zero_forcing_drift_pct,
)

ABLATION_VARIANTS: tuple[str, ...] = (
    "fixed_operator",
    "no_koopman",
    "no_directional_attention",
    "no_species_switching",
    "deterministic_assimilation",
    "no_isotope_sharing",
    "no_volatilization_gateway",
    "no_conservative_projection",
    "full",
)

ROBUSTNESS_CONDITIONS: tuple[str, ...] = (
    "full_info",
    "thin_75",
    "thin_50",
    "thin_25",
    "no_speciation",
    "no_soc_doc",
    "no_deposition",
    "coarser_2x",
    "finer_2x",
)


def _perturb_sample_for_robustness(
    sample: FieldSample,
    condition: str,
    seed: int = 13,
) -> FieldSample:
    """Create a Table VII robustness/stress-test version of a FieldSample."""
    s = copy.deepcopy(sample)
    rng = np.random.default_rng(seed)

    if condition == "full_info":
        return s

    if condition in ("thin_75", "thin_50", "thin_25"):
        keep = {"thin_75": 0.75, "thin_50": 0.50, "thin_25": 0.25}[condition]
        _, nz, h, w = s.state_t.shape
        mask = torch.from_numpy((rng.random((1, 1, h, w)) < keep).astype(np.float32))
        s.obs_info_field = mask.expand(1, nz, h, w).clone()
        # Keep observed pixels, replace unobserved input state pixels with training-domain mean
        mean_val = s.state_t.mean(dim=(2, 3), keepdim=True)
        s.state_t = s.state_t * mask + mean_val * (1.0 - mask)
        return s

    if condition == "no_speciation":
        # Strict missing-speciation test (Sec. IV.E): provide only total iodine + covariates
        tot = s.state_t.sum(dim=0, keepdim=True)
        s.state_t = tot.expand_as(s.state_t) / float(s.state_t.shape[0])
        if s.species_mask is not None:
            s.species_mask = torch.zeros_like(s.species_mask)
        return s

    if condition == "no_soc_doc":
        if s.forcing_mask is None:
            s.forcing_mask = torch.ones_like(s.forcing)
        for k in ("SOC", "DOC"):
            idx = FORCING_INDEX[k]
            s.forcing[idx] = 0.0
            s.forcing_mask[idx] = 0.0
        return s

    if condition == "no_deposition":
        if s.forcing_mask is None:
            s.forcing_mask = torch.ones_like(s.forcing)
        for k in ("D_wet", "D_dry"):
            idx = FORCING_INDEX[k]
            s.forcing[idx] = 0.0
            s.forcing_mask[idx] = 0.0
        return s

    if condition == "coarser_2x":
        x_c, v_c = coarsen_field_conservative(s.state_t.unsqueeze(0), s.volumes.unsqueeze(0), factor=2)
        s.state_t = x_c.squeeze(0)
        s.volumes = v_c.squeeze(0)
        s.forcing = torch.nn.functional.avg_pool3d(s.forcing.unsqueeze(0), kernel_size=(1, 2, 2), stride=(1, 2, 2)).squeeze(0)
        if s.forcing_mask is not None:
            s.forcing_mask = torch.nn.functional.avg_pool3d(
                s.forcing_mask.unsqueeze(0), kernel_size=(1, 2, 2), stride=(1, 2, 2)
            ).squeeze(0).round()
        if s.obs_info_field is not None:
            s.obs_info_field = torch.nn.functional.avg_pool3d(
                s.obs_info_field.unsqueeze(0), kernel_size=(1, 2, 2), stride=(1, 2, 2)
            ).squeeze(0)
        if s.topo_grad is not None:
            s.topo_grad = torch.nn.functional.avg_pool2d(s.topo_grad.unsqueeze(0), kernel_size=2, stride=2).squeeze(0)
        if s.canopy_extra is not None:
            s.canopy_extra = torch.nn.functional.avg_pool2d(s.canopy_extra.unsqueeze(0), kernel_size=2, stride=2).squeeze(0)
        if s.state_next is not None:
            xn_c, _ = coarsen_field_conservative(s.state_next.unsqueeze(0), sample.volumes.unsqueeze(0), factor=2)
            s.state_next = xn_c.squeeze(0)
            top_idx = 1 if s.state_next.shape[1] > 1 else 0
            s.total_i_target = s.state_next[:, top_idx].sum(dim=0)
            s.total_i_mask = torch.ones_like(s.total_i_target)
            s.species_target = s.state_next / s.state_next.sum(dim=0, keepdim=True).clamp_min(1e-8)
        if s.state_t_129 is not None:
            s.state_t_129 = coarsen_field_conservative(s.state_t_129.unsqueeze(0), sample.volumes.unsqueeze(0), factor=2)[0].squeeze(0)
        if s.state_next_129 is not None:
            s.state_next_129 = coarsen_field_conservative(s.state_next_129.unsqueeze(0), sample.volumes.unsqueeze(0), factor=2)[0].squeeze(0)
        if s.external_source_129 is not None:
            s.external_source_129 = coarsen_field_conservative(s.external_source_129.unsqueeze(0), sample.volumes.unsqueeze(0), factor=2)[0].squeeze(0)
        return s

    if condition == "finer_2x":
        x_f, v_f = refine_field_conservative(s.state_t.unsqueeze(0), s.volumes.unsqueeze(0), factor=2)
        s.state_t = x_f.squeeze(0)
        s.volumes = v_f.squeeze(0)
        s.forcing = s.forcing.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
        if s.forcing_mask is not None:
            s.forcing_mask = s.forcing_mask.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
        if s.obs_info_field is not None:
            s.obs_info_field = s.obs_info_field.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
        if s.topo_grad is not None:
            s.topo_grad = s.topo_grad.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
        if s.canopy_extra is not None:
            s.canopy_extra = s.canopy_extra.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
        if s.state_next is not None:
            xn_f, _ = refine_field_conservative(s.state_next.unsqueeze(0), sample.volumes.unsqueeze(0), factor=2)
            s.state_next = xn_f.squeeze(0)
            top_idx = 1 if s.state_next.shape[1] > 1 else 0
            s.total_i_target = s.state_next[:, top_idx].sum(dim=0)
            s.total_i_mask = torch.ones_like(s.total_i_target)
            s.species_target = s.state_next / s.state_next.sum(dim=0, keepdim=True).clamp_min(1e-8)
        if s.state_t_129 is not None:
            s.state_t_129 = refine_field_conservative(s.state_t_129.unsqueeze(0), sample.volumes.unsqueeze(0), factor=2)[0].squeeze(0)
        if s.state_next_129 is not None:
            s.state_next_129 = refine_field_conservative(s.state_next_129.unsqueeze(0), sample.volumes.unsqueeze(0), factor=2)[0].squeeze(0)
        if s.external_source_129 is not None:
            s.external_source_129 = refine_field_conservative(s.external_source_129.unsqueeze(0), sample.volumes.unsqueeze(0), factor=2)[0].squeeze(0)
        return s

    raise ValueError(f"Unknown robustness condition '{condition}'")


@torch.no_grad()
def evaluate_iodomorph_on_suite(
    model: IodoMORPH,
    suite: SyntheticBenchmarkSuite,
    device: str = "cpu",
    n_samples: int = 8,
) -> dict[str, float]:
    """Evaluate IodoMORPH across T1-T5 metrics (spatial, profile, speciation, OOD, long-horizon, isotopes)."""
    dev = torch.device(device)
    model.to(dev)
    model.eval()

    # T1 Spatial & probabilistic metrics
    t1_maes, t1_rmses, t1_r2s, t1_crps, t1_picps, t1_mpiws, t1_nlls = [], [], [], [], [], [], []
    t1_ssims, t1_vario, t1_pibs, t1_emds, t1_jsds, t1_mces, t1_pcis = [], [], [], [], [], [], []
    t1_nmaes, prof_nmaes = [], []

    for s in suite.test_rasters:
        out = forward_sample_iodomorph(model, s, dev, n_samples=n_samples)
        yt = s.total_i_target.detach().cpu().numpy()
        yp = out.topsoil_decoded["pred_mean"].squeeze(0).detach().cpu().numpy()
        ens = out.topsoil_decoded["pred_particles"].squeeze(1).detach().cpu().numpy()
        mu_log = out.topsoil_decoded["mu_log"].squeeze(0).detach().cpu().numpy()
        sig_log = out.topsoil_decoded["sigma_log"].squeeze(0).detach().cpu().numpy()
        nu = out.topsoil_decoded["nu"].squeeze(0).detach().cpu().numpy()

        t1_maes.append(mae(yt, yp))
        t1_nmaes.append(nmae(yt, yp))
        t1_rmses.append(rmse(yt, yp))
        t1_r2s.append(r2_score(yt, yp))
        t1_crps.append(crps_ensemble(yt, ens))
        picp, mpiw = picp_and_mpiw(yt, mu_log, sig_log, nu=nu)
        t1_picps.append(picp)
        t1_mpiws.append(mpiw)
        t1_nlls.append(student_t_nll_np(yt, mu_log, sig_log, nu=nu))
        t1_ssims.append(ssim_2d(yt, yp))
        t1_vario.append(semivariogram_error(yt, yp))

        if s.state_next is not None:
            prof_true = s.state_next.sum(dim=0).detach().cpu().numpy()
            prof_pred = out.state_mean.squeeze(0).sum(dim=0).detach().cpu().numpy()
            dz_np = s.dz.detach().cpu().numpy() if s.dz is not None else None
            z_np = s.z_coords.detach().cpu().numpy() if s.z_coords is not None else None
            prof_nmaes.append(nmae(prof_true, prof_pred))
            t1_pibs.append(abs(profile_integral_bias(prof_true, prof_pred, dz=dz_np)))
            t1_emds.append(depth_emd(prof_true, prof_pred, z_coords=z_np, dz=dz_np))
            sp_t = s.species_target.detach().cpu().numpy()
            sp_p = out.species_fractions_mean.squeeze(0).detach().cpu().numpy()
            t1_jsds.append(jsd_species(sp_t, sp_p, axis=0))

        t1_mces.append(float(out.mce.mean().item()))
        t1_pcis.append(100.0 * float(out.pci.mean().item()))

    # T3 Speciation kinetics (I- and IO3- RMSE) & OOD-organic / OOD-acidic MAE
    im_rmses, io3_rmses = [], []
    for inc in suite.incubations[:6]:
        out = forward_sample_iodomorph(model, inc, dev, n_samples=max(2, n_samples // 2))
        st = inc.state_next.detach().cpu().numpy()
        sp = out.state_mean.squeeze(0).detach().cpu().numpy()
        im_rmses.append(rmse(st[0], sp[0]))
        io3_rmses.append(rmse(st[1], sp[1]))

    ood_org_maes = [
        mae(s.total_i_target.numpy(), forward_sample_iodomorph(model, s, dev, n_samples=4).topsoil_decoded["pred_mean"].squeeze(0).cpu().numpy())
        for s in suite.ood_organic
    ]
    ood_acid_maes = [
        mae(s.total_i_target.numpy(), forward_sample_iodomorph(model, s, dev, n_samples=4).topsoil_decoded["pred_mean"].squeeze(0).cpu().numpy())
        for s in suite.ood_acidic
    ]

    # Wet-pulse lag error
    wp_times, wp_true_deep, wp_pred_deep = [], [], []
    for s in suite.wet_pulse_series:
        out = forward_sample_iodomorph(model, s, dev, n_samples=2)
        wp_times.append(s.dt_days)
        wp_true_deep.append(float(s.state_next[:, -1].sum().item()))
        wp_pred_deep.append(float(out.state_mean[0, :, -1].sum().item()))
    wp_lag = wet_pulse_lag_error(np.array(wp_times), np.array(wp_true_deep), np.array(wp_pred_deep))

    # T4 Long-horizon (10-y, 100-y), zero-forcing drift, Koopman tau error
    nmae_10y, nmae_100y, tau_errs, non_neg_rates = [], [], [], []
    for s in suite.long_horizon:
        out = forward_sample_iodomorph(model, s, dev, n_samples=4)
        st = s.state_next.numpy()
        sp = out.state_mean.squeeze(0).cpu().numpy()
        non_neg_rates.append(non_negative_rate(sp))
        if abs(s.dt_days / 365.25 - 10.0) < 1.0:
            nmae_10y.append(nmae(st, sp))
        elif abs(s.dt_days / 365.25 - 100.0) < 5.0:
            nmae_100y.append(nmae(st, sp))
        if out.koopman_tau_days is not None and s.true_tau_days is not None:
            tau_errs.append(tau_relative_error_pct(s.true_tau_days, out.koopman_tau_days.cpu().numpy()))

    drifts_100y = []
    for s in suite.zero_forcing_drift:
        out = forward_sample_iodomorph(model, s, dev, n_samples=2, zero_net_forcing=True)
        b_init = float(compute_inventory(s.state_t.unsqueeze(0).to(dev), s.volumes.unsqueeze(0).to(dev)).item())
        b_fin = float(compute_inventory(out.state_mean, s.volumes.unsqueeze(0).to(dev)).item())
        drifts_100y.append(zero_forcing_drift_pct(b_init, b_fin))

    # T5 Dual isotope ratio MAE & direction consistency
    r_base_t, r_base_p, r_high_t, r_high_p = [], [], [], []
    for sb, sh in zip(suite.dual_isotope_base, suite.dual_isotope_high):
        ob = forward_sample_iodomorph(model, sb, dev, n_samples=4)
        oh = forward_sample_iodomorph(model, sh, dev, n_samples=4)
        if sb.isotope_ratio_target is not None and ob.isotope_output is not None:
            r_base_t.append(sb.isotope_ratio_target)
            r_base_p.append(float(ob.isotope_output["ratio_mean"].item()))
        if sh.isotope_ratio_target is not None and oh.isotope_output is not None:
            r_high_t.append(sh.isotope_ratio_target)
            r_high_p.append(float(oh.isotope_output["ratio_mean"].item()))

    iso_mae = log_isotope_ratio_mae(np.array(r_base_t + r_high_t), np.array(r_base_p + r_high_p)) if r_base_t else 0.0
    iso_dir = (
        isotope_direction_consistency(np.array(r_base_t), np.array(r_high_t), np.array(r_base_p), np.array(r_high_p))
        if r_base_t and r_high_t
        else 0.0
    )

    return {
        "spatial_mae": float(np.mean(t1_maes)),
        "spatial_nmae": float(np.mean(t1_nmaes)),
        "spatial_rmse": float(np.mean(t1_rmses)),
        "spatial_r2": float(np.mean(t1_r2s)),
        "profile_nmae": float(np.mean(prof_nmaes)) if prof_nmaes else 0.0,
        "pib_pct": float(np.mean(t1_pibs)) if t1_pibs else 0.0,
        "depth_emd": float(np.mean(t1_emds)) if t1_emds else 0.0,
        "jsd": float(np.mean(t1_jsds)) if t1_jsds else 0.0,
        "crps": float(np.mean(t1_crps)),
        "picp_95": float(np.mean(t1_picps)),
        "mpiw_95": float(np.mean(t1_mpiws)),
        "nll": float(np.mean(t1_nlls)),
        "ssim": float(np.mean(t1_ssims)),
        "semivariogram_err": float(np.mean(t1_vario)),
        "mce_pct": float(np.mean(t1_mces)),
        "pci_pct": float(np.mean(t1_pcis)),
        "iodide_kinetic_rmse": float(np.mean(im_rmses)) if im_rmses else 0.0,
        "iodate_kinetic_rmse": float(np.mean(io3_rmses)) if io3_rmses else 0.0,
        "wet_pulse_lag_err": wp_lag,
        "ood_organic_mae": float(np.mean(ood_org_maes)),
        "ood_acidic_mae": float(np.mean(ood_acid_maes)),
        "nmae_10y": float(np.mean(nmae_10y)) if nmae_10y else 0.0,
        "nmae_100y": float(np.mean(nmae_100y)) if nmae_100y else 0.0,
        "drift_100y_pct": float(np.mean(drifts_100y)) if drifts_100y else 0.0,
        "tau_error_pct": float(np.mean(tau_errs)) if tau_errs else 0.0,
        "non_negative_rate": float(np.mean(non_neg_rates)) if non_neg_rates else 1.0,
        "log_iso_ratio_mae": iso_mae,
        "iso_direction_consistency": iso_dir,
    }


@torch.no_grad()
def run_robustness_protocol(
    model: IodoMORPH,
    test_samples: list[FieldSample],
    device: str = "cpu",
    n_samples: int = 8,
    conditions: tuple[str, ...] = ROBUSTNESS_CONDITIONS,
) -> dict[str, dict[str, float]]:
    """Run all 9 Table VII robustness and resolution-transfer conditions."""
    dev = torch.device(device)
    model.to(dev)
    model.eval()
    results: dict[str, dict[str, float]] = {}
    base_mae: float | None = None

    for cond in conditions:
        maes, picps, mpiws, pcis, jsds, sp_stds, runtimes = [], [], [], [], [], [], []
        for idx, raw_s in enumerate(test_samples):
            s = _perturb_sample_for_robustness(raw_s, cond, seed=13 + idx)
            t0 = time.perf_counter()
            out = forward_sample_iodomorph(model, s, dev, n_samples=n_samples)
            runtimes.append((time.perf_counter() - t0) * 1000.0)

            yt = s.total_i_target.detach().cpu().numpy()
            yp = out.topsoil_decoded["pred_mean"].squeeze(0).detach().cpu().numpy()
            mu_log = out.topsoil_decoded["mu_log"].squeeze(0).detach().cpu().numpy()
            sig_log = out.topsoil_decoded["sigma_log"].squeeze(0).detach().cpu().numpy()
            nu = out.topsoil_decoded["nu"].squeeze(0).detach().cpu().numpy()

            maes.append(mae(yt, yp))
            picp, mpiw = picp_and_mpiw(yt, mu_log, sig_log, nu=nu)
            picps.append(picp)
            mpiws.append(mpiw)
            pcis.append(100.0 * float(out.pci.mean().item()))
            if s.species_target is not None:
                jsds.append(jsd_species(s.species_target.numpy(), out.species_fractions_mean.squeeze(0).cpu().numpy(), axis=0))
            sp_stds.append(float(out.species_fractions_std.mean().item()))

        mean_mae = float(np.mean(maes))
        if cond == "full_info":
            base_mae = max(mean_mae, 1e-8)
        results[cond] = {
            "mae": mean_mae,
            "rel_mae": mean_mae / (base_mae if base_mae is not None else max(mean_mae, 1e-8)),
            "picp_95": float(np.mean(picps)),
            "mpiw_95": float(np.mean(mpiws)),
            "pci_pct": float(np.mean(pcis)),
            "jsd": float(np.mean(jsds)) if jsds else 0.0,
            "species_uncertainty_std": float(np.mean(sp_stds)),
            "runtime_ms_per_tile": float(np.mean(runtimes)),
        }
    return results


def run_ablation_study(
    suite: SyntheticBenchmarkSuite,
    base_model_cfg: IodoMORPHConfig,
    train_cfg: TrainConfig,
    variants: tuple[str, ...] = ABLATION_VARIANTS,
    seed: int = 13,
    eval_samples: int = 6,
) -> dict[str, dict[str, float]]:
    """Train and evaluate Table VI ablation variants under identical splits and seed."""
    trainer = IodoMORPHTrainer(train_cfg)
    results: dict[str, dict[str, float]] = {}
    for var in variants:
        cfg = base_model_cfg.as_ablation(var)
        model = IodoMORPH(cfg)
        trainer.fit(
            model=model,
            train_rasters=suite.train_rasters,
            val_samples=suite.val_rasters,
            site_samples=suite.site_records,
            process_samples=suite.process_profiles,
            seed=seed,
        )
        metrics = evaluate_iodomorph_on_suite(model, suite, device=train_cfg.device, n_samples=eval_samples)
        if var == "no_conservative_projection":
            metrics["pci_pct"] = float("nan")
        results[var] = metrics
    return results


def run_sensitivity_sweep(
    suite: SyntheticBenchmarkSuite,
    base_model_cfg: IodoMORPHConfig,
    train_cfg: TrainConfig,
    param_name: str,
    values: list[int],
    seed: int = 13,
) -> dict[str, dict[str, float]]:
    """Run Sec. VI.E hyperparameter sensitivity sweep (e.g., n_regimes in [2,3,5,7,9])."""
    trainer = IodoMORPHTrainer(train_cfg)
    out: dict[str, dict[str, float]] = {}
    for val in values:
        cfg = copy.deepcopy(base_model_cfg)
        setattr(cfg, param_name, val)
        model = IodoMORPH(cfg)
        trainer.fit(
            model=model,
            train_rasters=suite.train_rasters,
            val_samples=suite.val_rasters,
            seed=seed,
        )
        out[f"{param_name}={val}"] = evaluate_iodomorph_on_suite(model, suite, device=train_cfg.device, n_samples=4)
    return out


def run_baseline_comparison(
    suite: SyntheticBenchmarkSuite,
    baseline_names: tuple[str, ...],
    compact: bool = True,
    epochs: int = 10,
    seed: int = 13,
    device: str = "cpu",
) -> dict[str, dict[str, float]]:
    """Train and evaluate selected Table I baselines on the same suite."""
    results: dict[str, dict[str, float]] = {}
    dev = torch.device(device)

    for name in baseline_names:
        model = build_baseline(name, compact=compact)
        if isinstance(model, XGBoostIodineBaseline):
            model.fit(suite.train_rasters, suite.val_rasters)
            maes, r2s, nlls, picps, pibs, jsds = [], [], [], [], [], []
            for s in suite.test_rasters:
                pred = model.predict_sample(s)
                yt = s.total_i_target.numpy()
                yp = pred["topsoil_pred"].squeeze(0).numpy()
                maes.append(mae(yt, yp))
                r2s.append(r2_score(yt, yp))
                mu_l = pred["topsoil_mu_log"].squeeze(0).numpy()
                sig_l = pred["topsoil_sigma_log"].squeeze(0).numpy()
                nu = pred["topsoil_nu"].squeeze(0).numpy()
                nlls.append(student_t_nll_np(yt, mu_l, sig_l, nu=nu))
                picps.append(picp_and_mpiw(yt, mu_l, sig_l, nu=nu)[0])
                prof_t = s.state_next.sum(dim=0).numpy()
                prof_p = pred["state_mean"].squeeze(0).sum(dim=0).numpy()
                pibs.append(abs(profile_integral_bias(prof_t, prof_p, dz=s.dz.numpy())))
                sp_p = pred["state_mean"].squeeze(0).numpy()
                sp_p = sp_p / np.clip(sp_p.sum(axis=0, keepdims=True), 1e-8, None)
                jsds.append(jsd_species(s.species_target.numpy(), sp_p, axis=0))
            results[name] = {
                "spatial_mae": float(np.mean(maes)),
                "spatial_r2": float(np.mean(r2s)),
                "pib_pct": float(np.mean(pibs)),
                "jsd": float(np.mean(jsds)),
                "picp_95": float(np.mean(picps)),
                "nll": float(np.mean(nlls)),
            }
        else:
            train_neural_baseline(model, suite.train_rasters, suite.val_rasters, epochs=epochs, seed=seed, device=device)
            model.eval()
            maes, r2s, nlls, picps, pibs, jsds, drifts = [], [], [], [], [], [], []
            with torch.no_grad():
                for s in suite.test_rasters:
                    out = model(
                        state_t=s.state_t.unsqueeze(0).to(dev),
                        forcing=s.forcing.unsqueeze(0).to(dev),
                        volumes=s.volumes.unsqueeze(0).to(dev),
                        dt_days=s.dt_days,
                        topo_grad=s.topo_grad.unsqueeze(0).to(dev) if s.topo_grad is not None else None,
                        canopy_extra=s.canopy_extra.unsqueeze(0).to(dev) if s.canopy_extra is not None else None,
                    )
                    yt = s.total_i_target.numpy()
                    yp = out["topsoil_pred"].squeeze(0).cpu().numpy()
                    maes.append(mae(yt, yp))
                    r2s.append(r2_score(yt, yp))
                    mu_l = out["topsoil_mu_log"].squeeze(0).cpu().numpy()
                    sig_l = out["topsoil_sigma_log"].squeeze(0).cpu().numpy()
                    nu = out["topsoil_nu"].squeeze(0).cpu().numpy()
                    nlls.append(student_t_nll_np(yt, mu_l, sig_l, nu=nu))
                    picps.append(picp_and_mpiw(yt, mu_l, sig_l, nu=nu)[0])
                    prof_t = s.state_next.sum(dim=0).numpy()
                    prof_p = out["state_mean"].squeeze(0).sum(dim=0).cpu().numpy()
                    pibs.append(abs(profile_integral_bias(prof_t, prof_p, dz=s.dz.numpy())))
                    sp_p = out["state_mean"].squeeze(0).cpu().numpy()
                    sp_p = sp_p / np.clip(sp_p.sum(axis=0, keepdims=True), 1e-8, None)
                    jsds.append(jsd_species(s.species_target.numpy(), sp_p, axis=0))

                for zs in suite.zero_forcing_drift:
                    zout = model(
                        state_t=zs.state_t.unsqueeze(0).to(dev),
                        forcing=zs.forcing.unsqueeze(0).to(dev),
                        volumes=zs.volumes.unsqueeze(0).to(dev),
                        dt_days=zs.dt_days,
                        zero_net_forcing=True,
                    )
                    b0 = float(compute_inventory(zs.state_t.unsqueeze(0).to(dev), zs.volumes.unsqueeze(0).to(dev)).item())
                    b1 = float(compute_inventory(zout["state_mean"], zs.volumes.unsqueeze(0).to(dev)).item())
                    drifts.append(zero_forcing_drift_pct(b0, b1))

            results[name] = {
                "spatial_mae": float(np.mean(maes)),
                "spatial_r2": float(np.mean(r2s)),
                "pib_pct": float(np.mean(pibs)),
                "jsd": float(np.mean(jsds)),
                "picp_95": float(np.mean(picps)),
                "nll": float(np.mean(nlls)),
                "drift_100y_pct": float(np.mean(drifts)) if drifts else 0.0,
            }
    return results
