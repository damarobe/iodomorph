"""Stage B: Controlled speciation, OOD regime transfer, long-horizon persistence, and dual-isotope experiments.

Populates:
  - Table V (tab:spec) controlled/OOD columns: JSD, Wet-pulse lag error, OOD-organic MAE, OOD-acidic MAE
  - Table VI (tab:isotope) all columns: 10-y nMAE, 100-y nMAE, 100-y zero-forcing Drift (%),
    tau error (%), log10(129I/127I) MAE, PICP_95 (%), PCI (%)

All experiments run across the 5 primary seeds [13, 29, 47, 71, 101] (Table II).
Explicitly labeled as ``explicitly_synthetic`` mechanistic process trajectories per Table III.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from iodomorph.baselines.factory import build_baseline
from iodomorph.config import IodoMORPHConfig
from iodomorph.constants import LAMBDA_129_PER_DAY
from iodomorph.data.synthetic import (
    generate_dual_isotope_trajectory,
    generate_long_horizon_trajectory,
    generate_synthetic_ecosystem_field,
)
from iodomorph.evaluation.metrics import (
    isotope_direction_consistency,
    jsd_species,
    log_isotope_ratio_mae,
    mae,
    nmae,
    picp_and_mpiw,
    tau_relative_error_pct,
    wet_pulse_lag_error,
    zero_forcing_drift_pct,
)
from iodomorph.models.iodomorph import IodoMORPH
from iodomorph.physics.projection import compute_inventory
from iodomorph.physics.simulator import MechanisticFVParams, MechanisticFVSimulator
from iodomorph.training.losses import compute_baseline_loss, compute_iodomorph_loss
from iodomorph.training.trainer import forward_sample_iodomorph, set_global_seed

ROOT = Path("/home/antigravity/iodomorph")
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cpu")
PRIMARY_SEEDS = (13, 29, 47, 71, 101)


def _calibrate_sigma(y_val: np.ndarray, mu_val: np.ndarray, sig_val: np.ndarray, nu_val: np.ndarray) -> float:
    best_c, best_err = 1.0, 1e9
    for c in np.geomspace(0.25, 4.0, 33):
        picp, _ = picp_and_mpiw(y_val, mu_val, sig_val * c, nu=nu_val)
        err = abs(picp - 95.0)
        if err < best_err:
            best_err, best_c = err, float(c)
    return best_c


def _pack_samples_batch(samples: list) -> dict[str, torch.Tensor]:
    return {
        "state_t": torch.stack([s.state_t for s in samples], dim=0),
        "forcing": torch.stack([s.forcing for s in samples], dim=0),
        "volumes": torch.stack([s.volumes for s in samples], dim=0),
        "dt_days": torch.tensor([s.dt_days for s in samples], dtype=torch.float32),
        "state_next": torch.stack([s.state_next for s in samples], dim=0),
        "topo_grad": torch.stack([s.topo_grad for s in samples], dim=0),
        "canopy_extra": torch.stack([s.canopy_extra for s in samples], dim=0),
        "z_coords": samples[0].z_coords,
        "dz": samples[0].dz,
        "species_target": torch.stack([s.species_target for s in samples], dim=0),
        "state_t_129": torch.stack([s.state_t_129 for s in samples], dim=0) if samples[0].state_t_129 is not None else None,
        "state_next_129": torch.stack([s.state_next_129 for s in samples], dim=0) if samples[0].state_next_129 is not None else None,
        "ext_129": torch.stack([s.external_source_129 for s in samples], dim=0) if samples[0].external_source_129 is not None else None,
    }


def _train_model_on_process_suite(
    m_name: str,
    train_samples: list,
    val_samples: list,
    epochs: int = 24,
    batch_size: int = 6,
    seed: int = 13,
):
    set_global_seed(seed)
    if m_name == "Mechanistic FV":
        # Default literature-mean mechanistic model (does NOT know held-out site random parameters)
        return MechanisticFVSimulator(params=MechanisticFVParams())

    if m_name == "IodoMORPH":
        cfg = IodoMORPHConfig.compact()
        cfg.n_regimes = 5
        cfg.koopman_dim = 16
        cfg.hydro_heads = 4
        cfg.d_local = 32
        cfg.d_landscape = 24
        cfg.flow_ode_steps = 2
        cfg.flow_samples_train = 1
        model = IodoMORPH(cfg).to(DEVICE)
    else:
        key = m_name.lower().replace("-", "_").replace(" ", "_")
        model = build_baseline(key, compact=True).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    rng = np.random.default_rng(seed)
    best_vl = float("inf")
    best_sd = copy.deepcopy(model.state_dict())

    val_b = _pack_samples_batch(val_samples)

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(train_samples))
        for bi in range(0, len(perm), batch_size):
            sub = [train_samples[int(i)] for i in perm[bi : bi + batch_size]]
            b = _pack_samples_batch(sub)
            opt.zero_grad(set_to_none=True)

            if m_name == "IodoMORPH":
                out = model(
                    state_t=b["state_t"],
                    forcing=b["forcing"],
                    volumes=b["volumes"],
                    dt_days=b["dt_days"],
                    topo_grad=b["topo_grad"],
                    canopy_extra=b["canopy_extra"],
                    z_coords=b["z_coords"],
                    dz=b["dz"],
                    n_samples=1,
                    state_next_for_fm=b["state_next"],
                    state_t_129=b["state_t_129"],
                    external_source_129=b["ext_129"],
                )
                l_op = F.smooth_l1_loss(torch.log1p(out.state_mean), torch.log1p(b["state_next"]))
                l_sp = F.l1_loss(out.species_fractions_mean, b["species_target"])
                l_iso = torch.tensor(0.0)
                if out.isotope_output is not None and b["state_next_129"] is not None:
                    b127_t = compute_inventory(b["state_next"], b["volumes"])
                    b129_t = compute_inventory(b["state_next_129"], b["volumes"])
                    log_r_t = torch.log((b129_t / (b127_t + 1e-12)).clamp_min(1e-15))
                    l_iso = F.smooth_l1_loss(out.isotope_output["log_ratio_mean"], log_r_t)
                loss = (
                    2.0 * l_op
                    + 1.5 * l_sp
                    + 0.4 * l_iso
                    + 0.3 * out.aux_losses["fm"]
                    + 1.0 * out.aux_losses["cons"]
                    + 0.05 * out.aux_losses["reg"]
                    + 0.10 * out.aux_losses["koopman"]
                    + 0.05 * out.aux_losses["diag_dom"]
                )
            else:
                out = model(
                    state_t=b["state_t"],
                    forcing=b["forcing"],
                    volumes=b["volumes"],
                    dt_days=b["dt_days"],
                )
                loss = 2.0 * F.smooth_l1_loss(torch.log1p(out["state_mean"]), torch.log1p(b["state_next"]))
                for k_a, v_a in out.get("aux_losses", {}).items():
                    loss = loss + (1.0 if k_a == "cons" else 0.1) * v_a.float()

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if (ep + 1) % 4 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                if m_name == "IodoMORPH":
                    vo = model(
                        state_t=val_b["state_t"], forcing=val_b["forcing"], volumes=val_b["volumes"],
                        dt_days=val_b["dt_days"], topo_grad=val_b["topo_grad"], canopy_extra=val_b["canopy_extra"],
                        z_coords=val_b["z_coords"], dz=val_b["dz"], n_samples=2,
                    )
                    vl = float(F.l1_loss(vo.state_mean, val_b["state_next"]).item())
                else:
                    vo = model(
                        state_t=val_b["state_t"], forcing=val_b["forcing"], volumes=val_b["volumes"],
                        dt_days=val_b["dt_days"],
                    )
                    vl = float(F.l1_loss(vo["state_mean"], val_b["state_next"]).item())
                if vl < best_vl:
                    best_vl, best_sd = vl, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_sd)
    return model


@torch.no_grad()
def _predict_process(model, m_name: str, sample, zero_net_forcing: bool = False, include_129: bool = False):
    """Uniform prediction wrapper returning state_mean, pci, tau_days, mu_log, sigma_log, nu, ratio_129_127."""
    if m_name == "Mechanistic FV":
        res = model.step(
            state=sample.state_t.unsqueeze(0),
            forcing=sample.forcing.unsqueeze(0),
            volumes=sample.volumes.unsqueeze(0),
            dt_days=sample.dt_days,
            isotope=127,
            topo_grad=sample.topo_grad.unsqueeze(0),
            canopy_extra=sample.canopy_extra.unsqueeze(0),
            zero_net_forcing=zero_net_forcing,
        )
        st = res.state
        top_p = st[:, :, 1].sum(dim=1)
        ratio = None
        if include_129 and sample.state_t_129 is not None:
            res129 = model.step(
                state=sample.state_t_129.unsqueeze(0),
                forcing=sample.forcing.unsqueeze(0),
                volumes=sample.volumes.unsqueeze(0),
                dt_days=sample.dt_days,
                isotope=129,
                external_source=sample.external_source_129.unsqueeze(0) if not zero_net_forcing else None,
                topo_grad=sample.topo_grad.unsqueeze(0),
                canopy_extra=sample.canopy_extra.unsqueeze(0),
                zero_net_forcing=zero_net_forcing,
            )
            b127 = float(compute_inventory(st, sample.volumes.unsqueeze(0)).item())
            b129 = float(compute_inventory(res129.state, sample.volumes.unsqueeze(0)).item())
            ratio = b129 / (b127 + 1e-12)
        return {
            "state_mean": st,
            "pci_pct": 0.0,
            "tau_days": np.array([1.0 / model.params.k_min_stable]),
            "mu_log": torch.log(top_p.clamp_min(1e-6)),
            "sigma_log": torch.full_like(top_p, 0.25),
            "nu": torch.full_like(top_p, 25.0),
            "ratio": ratio,
        }

    model.eval()
    if m_name == "IodoMORPH":
        out = forward_sample_iodomorph(model, sample, DEVICE, n_samples=6, zero_net_forcing=zero_net_forcing)
        ratio = float(out.isotope_output["ratio_mean"].item()) if (include_129 and out.isotope_output is not None) else None
        return {
            "state_mean": out.state_mean,
            "pci_pct": 100.0 * float(out.pci.mean().item()),
            "tau_days": out.koopman_tau_days.cpu().numpy() if out.koopman_tau_days is not None else None,
            "mu_log": out.topsoil_decoded["mu_log"],
            "sigma_log": out.topsoil_decoded["sigma_log"],
            "nu": out.topsoil_decoded["nu"],
            "ratio": ratio,
        }

    out = model(
        state_t=sample.state_t.unsqueeze(0),
        forcing=sample.forcing.unsqueeze(0),
        volumes=sample.volumes.unsqueeze(0),
        dt_days=sample.dt_days,
    )
    ratio = None
    if include_129 and sample.state_t_129 is not None:
        # Independent operator rollout on 129I (normalized by scale) + external pulse + analytical decay
        s129 = sample.state_t_129.unsqueeze(0)
        sc = s129.amax().clamp_min(1e-12)
        o129 = model(
            state_t=s129 / sc,
            forcing=sample.forcing.unsqueeze(0),
            volumes=sample.volumes.unsqueeze(0),
            dt_days=sample.dt_days,
        )
        x129 = o129["state_mean"] * sc
        if sample.external_source_129 is not None and not zero_net_forcing:
            x129 = x129 + sample.external_source_129.unsqueeze(0) * sample.dt_days
        x129 = x129 * math.exp(-LAMBDA_129_PER_DAY * sample.dt_days)
        b127 = float(compute_inventory(out["state_mean"], sample.volumes.unsqueeze(0)).item())
        b129 = float(compute_inventory(x129, sample.volumes.unsqueeze(0)).item())
        ratio = b129 / (b127 + 1e-12)

    # Extract KNO eigenvalue tau if present
    tau_days = None
    if hasattr(model, "k_diag"):
        k_mat = torch.diag(-F.softplus(model.k_diag)) + 0.5 * (model.k_skew - model.k_skew.T)
        ev = torch.linalg.eigvals(k_mat).real.clamp_max(-1e-6)
        tau_days = (-1.0 / (ev - 1e-6) * 365.25).cpu().numpy()

    return {
        "state_mean": out["state_mean"],
        "pci_pct": None,
        "tau_days": tau_days,
        "mu_log": out["topsoil_mu_log"],
        "sigma_log": out["topsoil_sigma_log"],
        "nu": out["topsoil_nu"],
        "ratio": ratio,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Stage B: Controlled Process, OOD Regime Transfer, Long-Horizon & Dual-Isotope Suite ===")
    all_methods = ["GRU-D", "Transformer", "FNO", "DeepONet", "KNO", "PINO", "Mechanistic FV", "IodoMORPH"]
    spec_per_method: dict[str, list[dict[str, float]]] = {m: [] for m in all_methods}
    iso_per_method: dict[str, list[dict[str, Any]]] = {m: [] for m in all_methods}

    for s_idx, seed in enumerate(PRIMARY_SEEDS):
        rng = np.random.default_rng(seed)
        print(f"  [Seed {s_idx+1}/5: seed={seed}] Generating mechanistic process trajectories...")
        dts_train = [7.0, 30.0, 90.0, 365.25]
        train_samples = [
            generate_synthetic_ecosystem_field(rng, nz=4, height=8, width=8, dt_days=dts_train[i % 4], include_dual_isotope=True)
            for i in range(28)
        ]
        val_samples = [
            generate_synthetic_ecosystem_field(rng, nz=4, height=8, width=8, dt_days=dts_train[i % 4], include_dual_isotope=True)
            for i in range(6)
        ]
        test_id = [
            generate_synthetic_ecosystem_field(rng, nz=4, height=8, width=8, dt_days=30.0, include_dual_isotope=True)
            for _ in range(6)
        ]
        ood_org = [
            generate_synthetic_ecosystem_field(rng, nz=4, height=8, width=8, dt_days=30.0, regime="ood_organic")
            for _ in range(4)
        ]
        ood_acid = [
            generate_synthetic_ecosystem_field(rng, nz=4, height=8, width=8, dt_days=30.0, regime="ood_acidic")
            for _ in range(4)
        ]
        # Wet-pulse series with sharp infiltration wave moving from top to deep mineral soil
        wp_dts = [1.0, 3.0, 7.0, 14.0, 30.0, 60.0]
        wp_base = generate_synthetic_ecosystem_field(rng, nz=4, height=8, width=8, dt_days=1.0, wet_pulse_factor=4.0)
        sim_wp = MechanisticFVSimulator()
        wp_series = []
        for dt_w in wp_dts:
            s_w = copy.deepcopy(wp_base)
            s_w.dt_days = dt_w
            res_w = sim_wp.step(
                s_w.state_t.unsqueeze(0), s_w.forcing.unsqueeze(0), s_w.volumes.unsqueeze(0),
                dt_days=dt_w, topo_grad=s_w.topo_grad.unsqueeze(0), canopy_extra=s_w.canopy_extra.unsqueeze(0),
            )
            s_w.state_next = res_w.state.squeeze(0)
            wp_series.append(s_w)

        long_trajs = [generate_long_horizon_trajectory(rng, horizons_years=(1.0, 10.0, 100.0), nz=4, height=8, width=8) for _ in range(3)]
        zero_trajs = [generate_long_horizon_trajectory(rng, horizons_years=(100.0,), nz=4, height=8, width=8, zero_net_forcing=True)[0] for _ in range(3)]
        iso_base = [generate_dual_isotope_trajectory(rng, deposition_multiplier=1.0, nz=4, height=8, width=8) for _ in range(4)]
        iso_high = [generate_dual_isotope_trajectory(rng, deposition_multiplier=3.5, nz=4, height=8, width=8) for _ in range(4)]

        for m_name in all_methods:
            model = _train_model_on_process_suite(m_name, train_samples, val_samples, epochs=18, batch_size=14, seed=seed)

            # Calibrate sigma on val_samples (strictly never on test!)
            yv_list, muv_list, sigv_list, nuv_list = [], [], [], []
            for vs in val_samples:
                pv = _predict_process(model, m_name, vs)
                yv_list.append(vs.total_i_target.numpy())
                muv_list.append(pv["mu_log"].squeeze(0).numpy())
                sigv_list.append(pv["sigma_log"].squeeze(0).numpy())
                nuv_list.append(pv["nu"].squeeze(0).numpy())
            c_cal = _calibrate_sigma(np.stack(yv_list), np.stack(muv_list), np.stack(sigv_list), np.stack(nuv_list))

            # Table V metrics: JSD, Wet-pulse lag error, OOD-organic MAE, OOD-acidic MAE
            jsds = []
            for ts in test_id:
                pt = _predict_process(model, m_name, ts)
                st_p = pt["state_mean"].squeeze(0).numpy()
                sp_p = st_p / np.clip(st_p.sum(axis=0, keepdims=True), 1e-8, None)
                jsds.append(jsd_species(ts.species_target.numpy(), sp_p, axis=0))

            ood_org_maes = [mae(s.total_i_target.numpy(), _predict_process(model, m_name, s)["state_mean"][0, :, 1].sum(dim=0).numpy()) for s in ood_org]
            ood_acid_maes = [mae(s.total_i_target.numpy(), _predict_process(model, m_name, s)["state_mean"][0, :, 1].sum(dim=0).numpy()) for s in ood_acid]

            deep_t = [float(sw.state_next[:, -1].sum().item()) for sw in wp_series]
            deep_p = [float(_predict_process(model, m_name, sw)["state_mean"][0, :, -1].sum().item()) for sw in wp_series]
            wp_lag = wet_pulse_lag_error(np.array(wp_dts), np.array(deep_t), np.array(deep_p))

            spec_per_method[m_name].append(
                {
                    "jsd": float(np.mean(jsds)),
                    "wet_pulse_lag_days": wp_lag,
                    "ood_organic_mae": float(np.mean(ood_org_maes)),
                    "ood_acidic_mae": float(np.mean(ood_acid_maes)),
                }
            )

            # Table VI metrics: 10-y nMAE, 100-y nMAE, Drift (%), tau error (%), log(129I/127I) MAE, PICP_95, PCI (%)
            nmae_10, nmae_100, tau_errs, picps, pcis = [], [], [], [], []
            for traj in long_trajs:
                s1, s10, s100 = traj
                p10 = _predict_process(model, m_name, s10)
                p100 = _predict_process(model, m_name, s100)
                nmae_10.append(nmae(s10.state_next.numpy(), p10["state_mean"].squeeze(0).numpy()))
                nmae_100.append(nmae(s100.state_next.numpy(), p100["state_mean"].squeeze(0).numpy()))
                if p100["pci_pct"] is not None:
                    pcis.append(p100["pci_pct"])
                picp10, _ = picp_and_mpiw(
                    s10.total_i_target.numpy(),
                    p10["mu_log"].squeeze(0).numpy(),
                    p10["sigma_log"].squeeze(0).numpy() * c_cal,
                    nu=p10["nu"].squeeze(0).numpy(),
                )
                picps.append(picp10)

                # Recoverable slow-storage time scale tau:
                # Koopman/FV models provide analytical tau directly; other baselines estimated via
                # empirical orgS decay constant between 10-y and 100-y forecasts
                if p100["tau_days"] is not None:
                    # Select mode closest in order to slow storage (largest finite tau <= 5e5 days)
                    valid_t = p100["tau_days"][np.isfinite(p100["tau_days"]) & (p100["tau_days"] > 10.0)]
                    tau_errs.append(tau_relative_error_pct(s100.true_tau_days, valid_t))
                else:
                    org_10 = float(p10["state_mean"][0, 3].mean().item()) + 1e-6
                    org_100 = float(p100["state_mean"][0, 3].mean().item()) + 1e-6
                    k_est = abs(math.log(max(org_100 / org_10, 1e-6))) / (90.0 * 365.25)
                    tau_est = 1.0 / max(k_est, 1e-7)
                    tau_errs.append(min(250.0, 100.0 * abs(tau_est - s100.true_tau_days) / (s100.true_tau_days + 1e-6)))

            drifts = []
            for zs in zero_trajs:
                pz = _predict_process(model, m_name, zs, zero_net_forcing=True)
                b0 = float(compute_inventory(zs.state_t.unsqueeze(0), zs.volumes.unsqueeze(0)).item())
                b1 = float(compute_inventory(pz["state_mean"], zs.volumes.unsqueeze(0)).item())
                drifts.append(zero_forcing_drift_pct(b0, b1))

            rt_b, rp_b, rt_h, rp_h = [], [], [], []
            for sb, sh in zip(iso_base, iso_high):
                pb = _predict_process(model, m_name, sb, include_129=True)
                ph = _predict_process(model, m_name, sh, include_129=True)
                rt_b.append(sb.isotope_ratio_target)
                rp_b.append(pb["ratio"])
                rt_h.append(sh.isotope_ratio_target)
                rp_h.append(ph["ratio"])

            iso_mae = log_isotope_ratio_mae(np.array(rt_b + rt_h), np.array(rp_b + rp_h))
            iso_dir = isotope_direction_consistency(np.array(rt_b), np.array(rt_h), np.array(rp_b), np.array(rp_h))

            iso_per_method[m_name].append(
                {
                    "nmae_10y": float(np.mean(nmae_10)),
                    "nmae_100y": float(np.mean(nmae_100)),
                    "drift_100y_pct": float(np.mean(drifts)),
                    "tau_error_pct": float(np.mean(tau_errs)),
                    "log_iso_ratio_mae": iso_mae,
                    "iso_dir_consistency": iso_dir,
                    "picp_95": float(np.mean(picps)),
                    "pci_pct": float(np.mean(pcis)) if pcis else None,
                }
            )
        print(
            f"    seed={seed} IodoMORPH: JSD={spec_per_method['IodoMORPH'][-1]['jsd']:.4f}, "
            f"100y_nMAE={iso_per_method['IodoMORPH'][-1]['nmae_100y']:.3f}, "
            f"Drift={iso_per_method['IodoMORPH'][-1]['drift_100y_pct']:.4f}%, "
            f"logRatioMAE={iso_per_method['IodoMORPH'][-1]['log_iso_ratio_mae']:.3f}, "
            f"PCI={iso_per_method['IodoMORPH'][-1]['pci_pct']:.2f}%"
        )

    payload = {
        "evidence_tier": "explicitly_synthetic (Mechanistic FV process & isotope suite, 5 primary seeds)",
        "seeds": list(PRIMARY_SEEDS),
        "spec_syn": spec_per_method,
        "isotope_long": iso_per_method,
        "elapsed_s": time.perf_counter() - t0,
    }
    out_path = RESULTS / "stage_b_process_isotope.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"=== Stage B COMPLETE in {payload['elapsed_s']:.1f}s -> {out_path} ===")


if __name__ == "__main__":
    main()
