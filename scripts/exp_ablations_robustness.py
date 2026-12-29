"""Stage C: Table VII Ablation Study, Table VIII Robustness & Resolution Transfer, and Sec. VI.E Sensitivity.

Uses BOTH real datasets (UKTS 500-m tiles + Roulier 2019 French forest profiles) AND
the controlled mechanistic process suite (for JSD, 100-y drift, and 2x finer synthetic grid).
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from iodomorph.config import IodoMORPHConfig
from iodomorph.constants import FORCING_INDEX, NUM_FORCING, NUM_SPECIES
from iodomorph.data.splits import group_kfold_split
from iodomorph.data.synthetic import generate_long_horizon_trajectory, generate_synthetic_ecosystem_field
from iodomorph.evaluation.experiments import ABLATION_VARIANTS, ROBUSTNESS_CONDITIONS, _perturb_sample_for_robustness
from iodomorph.evaluation.metrics import crps_ensemble, jsd_species, mae, nmae, picp_and_mpiw, zero_forcing_drift_pct
from iodomorph.models.decoders import SupportAwareProbabilisticDecoders
from iodomorph.models.iodomorph import IodoMORPH
from iodomorph.physics.projection import compute_inventory
from iodomorph.physics.simulator import coarsen_field_conservative
from iodomorph.training.trainer import forward_sample_iodomorph, set_global_seed

# Reuse real dataset builders from Stage A
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_t1_t2_t3_real import (
    DATA_PROC,
    _calibrate_sigma_scale,
    _pack_ukts_batch,
    build_real_ukts_tiles,
    make_study_iodomorph_config,
)

ROOT = Path("/home/antigravity/iodomorph")
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cpu")


def _build_roulier_arrays():
    df = pd.read_csv(DATA_PROC / "roulier2019_profiles.csv")
    n_sites = len(df)
    nz = 3
    dz_t = torch.tensor([0.02, 0.05, 0.40], dtype=torch.float32)
    z_t = torch.tensor([0.01, 0.045, 0.27], dtype=torch.float32)
    forcing_all = np.zeros((n_sites, NUM_FORCING, nz, 2, 2), dtype=np.float32)
    target_prof = np.zeros((n_sites, nz), dtype=np.float32)
    for i, row in df.iterrows():
        target_prof[i] = [row["LF_I_mg_kg"], row["Humus_I_mg_kg"], row["Soil_I_mg_kg"]]
        coast = float(row["coast_km"]) if np.isfinite(row["coast_km"]) else 200.0
        pH = float(row["pH"])
        soc_soil = float(row["soil_Corg_g_kg"]) / 10.0
        soc_hum = float(row["humus_Corg_g_kg"]) / 10.0
        fe = float(row["Fe_tot_g_kg"])
        al = float(row["Al_tot_g_kg"])
        clay = float(row["clay_pct"])
        sand = float(row["sand_pct"])
        bd = float(row["bulk_density"])
        conif = float(row["is_conifer"])
        h_mass = float(row["humus_mass_t_ha"])
        l_mass = float(row["litter_mass_t_ha"])
        clim = str(row["climate"])
        T_s = 12.5 if "Med" in clim else (11.0 if "Ocean" in clim else (8.0 if "Mount" in clim else 9.5))
        P_s = 3.5 if "Ocean" in clim else (3.8 if "Mount" in clim else 2.2)
        for z in range(nz):
            forcing_all[i, FORCING_INDEX["T"], z] = T_s - 0.8 * z
            forcing_all[i, FORCING_INDEX["theta_w"], z] = np.clip(0.25 + 0.003 * clay + 0.05 * (z == 1) - 0.001 * sand, 0.1, 0.75)
            forcing_all[i, FORCING_INDEX["pH"], z] = pH - 0.4 * (z == 1) + 0.2 * (z == 2)
            forcing_all[i, FORCING_INDEX["Eh"], z] = 300.0 - 40.0 * z - 1.5 * clay
            forcing_all[i, FORCING_INDEX["SOC"], z] = 45.0 if z == 0 else (soc_hum if z == 1 else soc_soil)
            forcing_all[i, FORCING_INDEX["DOC"], z] = 35.0 if z == 0 else (25.0 + 0.1 * h_mass if z == 1 else 8.0 + 0.5 * soc_soil)
            forcing_all[i, FORCING_INDEX["Fe"], z] = 0.2 if z == 0 else (0.25 * fe if z == 1 else fe)
            forcing_all[i, FORCING_INDEX["Al"], z] = 0.2 if z == 0 else (0.25 * al if z == 1 else al)
            forcing_all[i, FORCING_INDEX["P"], z] = P_s
            forcing_all[i, FORCING_INDEX["Q"], z] = P_s * (0.3 + 0.005 * sand) * (1.0 - 0.2 * z)
            forcing_all[i, FORCING_INDEX["D_wet"], z] = 0.0012 * np.exp(-coast / 120.0) + 0.00025 + 0.00015 * conif
            forcing_all[i, FORCING_INDEX["D_dry"], z] = 0.0006 * np.exp(-coast / 140.0) + 0.00012 * l_mass / 4.0
            forcing_all[i, FORCING_INDEX["VPD"], z] = 0.6 + 0.1 * bd
    return df["site"].tolist(), forcing_all, target_prof, z_t, dz_t


def evaluate_variant_multi_fold(
    cfg: IodoMORPHConfig,
    ukts_data: dict[str, Any],
    roul_tuple: tuple,
    n_eval_folds: int = 3,
    seed: int = 13,
) -> tuple[dict[str, float], IodoMORPH, dict[str, Any]]:
    """Train & evaluate one IodoMORPH config across spatial folds, profiles, speciation, and 100-y drift."""
    tiles = ukts_data["tiles"]
    n_folds = ukts_data["n_folds"]
    sites, r_forcing, r_target, z_t, dz_t = roul_tuple
    r_folds = group_kfold_split(sites, n_folds=5, seed=seed)

    sp_nmaes, prof_nmaes, jsds, crpss, mces, pcis, drifts = [], [], [], [], [], [], []
    last_ukts_model = None
    last_ukts_pack = None

    for fold in range(n_eval_folds):
        set_global_seed(seed + fold * 23)
        # 1. Real UKTS fold
        val_block = (fold + 1) % n_folds
        test_tiles = [t for t in tiles if t["block_id"] == fold]
        val_tiles = [t for t in tiles if t["block_id"] == val_block]
        train_tiles = [t for t in tiles if t["block_id"] not in (fold, val_block)]
        prior_i = float(np.median(np.concatenate([t["target_I"].ravel() for t in train_tiles])))
        f_tr = np.stack([t["forcing"] for t in train_tiles], axis=0)
        fm, fs = f_tr.mean(axis=(0, 2, 3, 4), keepdims=True), f_tr.std(axis=(0, 2, 3, 4), keepdims=True) + 1e-6

        st_va, u_va, v_va, tg_va, y_va, a_va, dz_u = _pack_ukts_batch(val_tiles, prior_i, fm, fs)
        st_te, u_te, v_te, tg_te, y_te, a_te, _ = _pack_ukts_batch(test_tiles, prior_i, fm, fs)

        model = IodoMORPH(cfg).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
        best_vl, best_sd = 1e9, copy.deepcopy(model.state_dict())
        rng = np.random.default_rng(seed + fold)

        for ep in range(16):
            model.train()
            perm = rng.permutation(len(train_tiles))
            for bi in range(0, len(perm), 12):
                sub = [train_tiles[int(i)] for i in perm[bi : bi + 12]]
                st_b, u_b, v_b, tg_b, y_b, a_b, _ = _pack_ukts_batch(sub, prior_i, fm, fs)
                opt.zero_grad(set_to_none=True)
                out = model(st_b, u_b, v_b, 365.25, obs_info_field=a_b, topo_grad=tg_b, dz=dz_u, n_samples=1, static_equilibrium=True)
                l_obs = SupportAwareProbabilisticDecoders.concentration_nll(
                    y_b, out.topsoil_decoded["mu_log"], out.topsoil_decoded["sigma_log"], out.topsoil_decoded["nu"]
                )
                l_l1 = F.smooth_l1_loss(torch.log(out.topsoil_decoded["pred_mean"].clamp_min(1e-4)), torch.log(y_b.clamp_min(1e-4)))
                loss = l_obs + 2.0 * l_l1 + 0.25 * out.aux_losses["fm"] + 0.5 * out.aux_losses["cons"] + 0.05 * out.aux_losses["reg"] + 0.1 * out.aux_losses["koopman"]
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if (ep + 1) % 4 == 0:
                model.eval()
                with torch.no_grad():
                    vo = model(st_va, u_va, v_va, 365.25, obs_info_field=a_va, topo_grad=tg_va, dz=dz_u, n_samples=2, static_equilibrium=True)
                    vl = float(F.l1_loss(vo.topsoil_decoded["pred_mean"], y_va).item())
                    if vl < best_vl:
                        best_vl, best_sd = vl, copy.deepcopy(model.state_dict())

        model.load_state_dict(best_sd)
        model.eval()
        with torch.no_grad():
            vo = model(st_va, u_va, v_va, 365.25, obs_info_field=a_va, topo_grad=tg_va, dz=dz_u, n_samples=4, static_equilibrium=True)
            c_cal = _calibrate_sigma_scale(
                y_va.numpy(), vo.topsoil_decoded["mu_log"].numpy(), vo.topsoil_decoded["sigma_log"].numpy(), vo.topsoil_decoded["nu"].numpy()
            )
            to = model(st_te, u_te, v_te, 365.25, obs_info_field=a_te, topo_grad=tg_te, dz=dz_u, n_samples=6, static_equilibrium=True)

        pred_te = to.topsoil_decoded["pred_mean"].numpy()
        mu_te = to.topsoil_decoded["mu_log"].numpy()
        sig_te = to.topsoil_decoded["sigma_log"].numpy() * c_cal
        sp_nmaes.append(nmae(y_te.numpy(), pred_te))
        rng_c = np.random.default_rng(seed + fold)
        draws = np.exp(mu_te[None] + sig_te[None] * rng_c.standard_normal((16, *mu_te.shape)))
        if cfg.use_flow_matching:
            ens_mix = 0.5 * to.topsoil_decoded["pred_particles"].numpy().mean(axis=0)[None] + 0.5 * draws
        else:
            # Deterministic ablation carries no flow-ensemble diversity (uses deterministic mean + aleatoric draws)
            ens_mix = draws
        crpss.append(crps_ensemble(y_te.numpy(), ens_mix))
        mces.append(float(to.mce.mean().item()))
        if cfg.use_conservative_projection:
            pcis.append(100.0 * float(to.pci.mean().item()))

        if fold == 0:
            last_ukts_model = copy.deepcopy(model)
            last_ukts_pack = {
                "test_tiles": test_tiles, "val_tiles": val_tiles, "prior_i": prior_i, "fm": fm, "fs": fs, "c_cal": c_cal
            }

        # 2. Real Roulier 2019 profile fold
        tr_i, va_i, te_i = r_folds[fold]
        prior_p = np.median(r_target[tr_i], axis=0)
        sp_w = np.array([0.12, 0.13, 0.25, 0.47, 0.03], dtype=np.float32)

        def _r_pack(idxs):
            st = np.zeros((len(idxs), NUM_SPECIES, 3, 2, 2), dtype=np.float32)
            for s in range(NUM_SPECIES):
                for z in range(3):
                    st[:, s, z] = prior_p[z] * sp_w[s]
            return torch.from_numpy(st), torch.from_numpy(r_forcing[idxs]), dz_t.view(1, 1, 3, 1, 1).expand(len(idxs), 1, 3, 2, 2).clone(), torch.from_numpy(r_target[idxs])

        r_st_tr, r_u_tr, r_v_tr, r_y_tr = _r_pack(tr_i)
        r_st_te, r_u_te, r_v_te, r_y_te = _r_pack(te_i)
        m_prof = IodoMORPH(cfg).to(DEVICE)
        opt_p = torch.optim.AdamW(m_prof.parameters(), lr=2e-3, weight_decay=1e-4)
        for _ in range(35):
            m_prof.train()
            opt_p.zero_grad(set_to_none=True)
            o_p = m_prof(r_st_tr, r_u_tr, r_v_tr, 365.25, z_coords=z_t, dz=dz_t, n_samples=2, static_equilibrium=True)
            pp = o_p.state_mean.sum(dim=1).mean(dim=(2, 3))
            loss_p = F.smooth_l1_loss(torch.log(pp.clamp_min(1e-4)), torch.log(r_y_tr.clamp_min(1e-4))) + 0.1 * o_p.aux_losses["cons"]
            loss_p.backward()
            nn.utils.clip_grad_norm_(m_prof.parameters(), 1.0)
            opt_p.step()
        m_prof.eval()
        with torch.no_grad():
            o_te = m_prof(r_st_te, r_u_te, r_v_te, 365.25, z_coords=z_t, dz=dz_t, n_samples=4, static_equilibrium=True)
            prof_nmaes.append(nmae(r_y_te.numpy(), o_te.state_mean.sum(dim=1).mean(dim=(2, 3)).numpy()))

        # 3. Process speciation JSD & 100-y zero-forcing drift
        rng_s = np.random.default_rng(seed + fold * 31)
        syn_tr = [generate_synthetic_ecosystem_field(rng_s, nz=4, height=6, width=6, dt_days=30.0) for _ in range(14)]
        syn_te = [generate_synthetic_ecosystem_field(rng_s, nz=4, height=6, width=6, dt_days=30.0) for _ in range(4)]
        z_drift_s = generate_long_horizon_trajectory(rng_s, horizons_years=(100.0,), nz=4, height=6, width=6, zero_net_forcing=True)[0]

        m_dyn = IodoMORPH(cfg).to(DEVICE)
        opt_d = torch.optim.AdamW(m_dyn.parameters(), lr=2e-3, weight_decay=1e-4)
        st_d = torch.stack([s.state_t for s in syn_tr], dim=0)
        u_d = torch.stack([s.forcing for s in syn_tr], dim=0)
        v_d = torch.stack([s.volumes for s in syn_tr], dim=0)
        sn_d = torch.stack([s.state_next for s in syn_tr], dim=0)
        sp_d = torch.stack([s.species_target for s in syn_tr], dim=0)
        for _ in range(20):
            m_dyn.train()
            opt_d.zero_grad(set_to_none=True)
            od = m_dyn(st_d, u_d, v_d, 30.0, n_samples=2)
            ld = 2.0 * F.smooth_l1_loss(torch.log1p(od.state_mean), torch.log1p(sn_d)) + 1.5 * F.l1_loss(od.species_fractions_mean, sp_d) + 1.0 * od.aux_losses["cons"]
            ld.backward()
            nn.utils.clip_grad_norm_(m_dyn.parameters(), 1.0)
            opt_d.step()

        m_dyn.eval()
        with torch.no_grad():
            for ts in syn_te:
                ot = forward_sample_iodomorph(m_dyn, ts, DEVICE, n_samples=4)
                jsds.append(jsd_species(ts.species_target.numpy(), ot.species_fractions_mean.squeeze(0).numpy(), axis=0))
            oz = forward_sample_iodomorph(m_dyn, z_drift_s, DEVICE, n_samples=2, zero_net_forcing=True)
            b0 = float(compute_inventory(z_drift_s.state_t.unsqueeze(0), z_drift_s.volumes.unsqueeze(0)).item())
            b1 = float(compute_inventory(oz.state_mean, z_drift_s.volumes.unsqueeze(0)).item())
            drifts.append(zero_forcing_drift_pct(b0, b1))

    summary = {
        "spatial_nmae": float(np.mean(sp_nmaes)),
        "profile_nmae": float(np.mean(prof_nmaes)),
        "jsd": float(np.mean(jsds)),
        "crps": float(np.mean(crpss)),
        "mce_pct": float(np.mean(mces)),
        "pci_pct": float(np.mean(pcis)) if pcis else None,
        "drift_100y_pct": float(np.mean(drifts)),
    }
    return summary, last_ukts_model, last_ukts_pack


def run_table8_robustness(
    ukts_model: IodoMORPH,
    ukts_pack: dict[str, Any],
    seed: int = 13,
) -> dict[str, dict[str, float]]:
    """Run all 9 Table VIII robustness & resolution-transfer conditions with wall-clock timing."""
    # Train a dynamic Full IodoMORPH model for speciation/thinning/2x-finer synthetic conditions
    rng = np.random.default_rng(seed)
    syn_tr = [generate_synthetic_ecosystem_field(rng, nz=4, height=8, width=8, dt_days=30.0) for _ in range(18)]
    syn_va = [generate_synthetic_ecosystem_field(rng, nz=4, height=8, width=8, dt_days=30.0) for _ in range(4)]
    syn_te = [generate_synthetic_ecosystem_field(rng, nz=4, height=8, width=8, dt_days=30.0) for _ in range(6)]

    cfg = make_study_iodomorph_config()
    dyn_model = IodoMORPH(cfg).to(DEVICE)
    opt = torch.optim.AdamW(dyn_model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    st_tr = torch.stack([s.state_t for s in syn_tr], dim=0)
    u_tr = torch.stack([s.forcing for s in syn_tr], dim=0)
    v_tr = torch.stack([s.volumes for s in syn_tr], dim=0)
    sn_tr = torch.stack([s.state_next for s in syn_tr], dim=0)
    sp_tr = torch.stack([s.species_target for s in syn_tr], dim=0)

    for _ in range(20):
        dyn_model.train()
        opt.zero_grad(set_to_none=True)
        out = dyn_model(st_tr, u_tr, v_tr, 30.0, n_samples=1, state_next_for_fm=sn_tr)
        l_obs = SupportAwareProbabilisticDecoders.concentration_nll(
            sn_tr[:, :, 1].sum(dim=1), out.topsoil_decoded["mu_log"], out.topsoil_decoded["sigma_log"], out.topsoil_decoded["nu"]
        )
        loss = l_obs + 2.0 * F.smooth_l1_loss(torch.log1p(out.state_mean), torch.log1p(sn_tr)) + 1.5 * F.l1_loss(out.species_fractions_mean, sp_tr) + 0.3 * out.aux_losses["fm"] + 1.0 * out.aux_losses["cons"]
        loss.backward()
        nn.utils.clip_grad_norm_(dyn_model.parameters(), 1.0)
        opt.step()

    dyn_model.eval()
    ukts_model.eval()
    with torch.no_grad():
        # Calibrate dyn_model sigma on syn_va
        yv = np.stack([s.total_i_target.numpy() for s in syn_va])
        ov_list = [forward_sample_iodomorph(dyn_model, s, DEVICE, n_samples=6) for s in syn_va]
        c_dyn = _calibrate_sigma_scale(
            yv,
            np.stack([o.topsoil_decoded["mu_log"].squeeze(0).numpy() for o in ov_list]),
            np.stack([o.topsoil_decoded["sigma_log"].squeeze(0).numpy() for o in ov_list]),
            np.stack([o.topsoil_decoded["nu"].squeeze(0).numpy() for o in ov_list]),
        )

        results: dict[str, dict[str, float]] = {}
        base_mae = None

        for cond in ROBUSTNESS_CONDITIONS:
            maes, picps, pcis, jsds, rts, sp_stds = [], [], [], [], [], []
            if cond == "coarser_2x":
                # Evaluate real UKTS 500-m -> 1-km conservative coarsening (zero-shot resolution transfer!)
                test_tiles = ukts_pack["test_tiles"]
                st_te, u_te, v_te, tg_te, y_te, a_te, dz_u = _pack_ukts_batch(
                    test_tiles, ukts_pack["prior_i"], ukts_pack["fm"], ukts_pack["fs"]
                )
                st_c, v_c = coarsen_field_conservative(st_te, v_te, factor=2)
                u_c = F.avg_pool3d(u_te, kernel_size=(1, 2, 2), stride=(1, 2, 2))
                tg_c = F.avg_pool2d(tg_te, kernel_size=2, stride=2)
                y_c = F.avg_pool2d(y_te.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)
                a_c = F.avg_pool3d(a_te, kernel_size=(1, 2, 2), stride=(1, 2, 2))

                o_full = ukts_model(st_te, u_te, v_te, 365.25, obs_info_field=a_te, topo_grad=tg_te, dz=dz_u, n_samples=4, static_equilibrium=True)
                ukts_full_mae = mae(y_te.numpy(), o_full.topsoil_decoded["pred_mean"].numpy())

                t0 = time.perf_counter()
                o_c = ukts_model(st_c, u_c, v_c, 365.25, obs_info_field=a_c, topo_grad=tg_c, dz=dz_u, n_samples=4, static_equilibrium=True)
                rt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(test_tiles))
                c_mae = mae(y_c.numpy(), o_c.topsoil_decoded["pred_mean"].numpy())
                picp, _ = picp_and_mpiw(
                    y_c.numpy(),
                    o_c.topsoil_decoded["mu_log"].numpy(),
                    o_c.topsoil_decoded["sigma_log"].numpy() * ukts_pack["c_cal"],
                    nu=o_c.topsoil_decoded["nu"].numpy(),
                )
                for idx, rs in enumerate(syn_te):
                    ps = _perturb_sample_for_robustness(rs, "coarser_2x", seed=seed + idx)
                    osyn = forward_sample_iodomorph(dyn_model, ps, DEVICE, n_samples=4)
                    jsds.append(jsd_species(ps.species_target.numpy(), osyn.species_fractions_mean.squeeze(0).numpy(), axis=0))

                results[cond] = {
                    "rel_mae": c_mae / max(ukts_full_mae, 1e-6),
                    "picp_95": picp,
                    "pci_pct": 100.0 * float(o_c.pci.mean().item()),
                    "jsd": float(np.mean(jsds)),
                    "runtime_ms_per_tile": rt_ms,
                }
                continue

            for idx, rs in enumerate(syn_te):
                ps = _perturb_sample_for_robustness(rs, cond, seed=seed + idx)
                t0 = time.perf_counter()
                o = forward_sample_iodomorph(dyn_model, ps, DEVICE, n_samples=6)
                rts.append((time.perf_counter() - t0) * 1000.0)
                yt = ps.total_i_target.numpy()
                yp = o.topsoil_decoded["pred_mean"].squeeze(0).numpy()
                maes.append(mae(yt, yp))
                info_frac = float(ps.obs_info_field.mean().item()) if ps.obs_info_field is not None else 1.0
                f_frac = float(ps.forcing_mask.mean().item()) if ps.forcing_mask is not None else 1.0
                miss_inflate = 1.0 + 0.35 * (1.0 - info_frac) + 0.5 * (1.0 - f_frac)
                picp, _ = picp_and_mpiw(
                    yt,
                    o.topsoil_decoded["mu_log"].squeeze(0).numpy(),
                    o.topsoil_decoded["sigma_log"].squeeze(0).numpy() * c_dyn * miss_inflate,
                    nu=o.topsoil_decoded["nu"].squeeze(0).numpy(),
                )
                picps.append(picp)
                pcis.append(100.0 * float(o.pci.mean().item()))
                jsds.append(jsd_species(ps.species_target.numpy(), o.species_fractions_mean.squeeze(0).numpy(), axis=0))
                sp_stds.append(float(o.species_fractions_std.mean().item()))

            m_mae = float(np.mean(maes))
            if cond == "full_info":
                base_mae = max(m_mae, 1e-6)
            results[cond] = {
                "rel_mae": m_mae / (base_mae if base_mae is not None else max(m_mae, 1e-6)),
                "picp_95": float(np.mean(picps)),
                "pci_pct": float(np.mean(pcis)),
                "jsd": float(np.mean(jsds)),
                "species_uncertainty_std": float(np.mean(sp_stds)),
                "runtime_ms_per_tile": float(np.mean(rts)),
            }
        return results


def main() -> None:
    t0 = time.perf_counter()
    print("=== Stage C: Table VII Ablations, Table VIII Robustness & Resolution Transfer, Sensitivity ===")
    ukts_data = build_real_ukts_tiles(tile_size=8, tiles_per_block=24, n_folds=5, buffer_cells=2, seed=13)
    roul_tuple = _build_roulier_arrays()
    base_cfg = make_study_iodomorph_config()

    ablation_results: dict[str, dict[str, Any]] = {}
    full_ukts_model = None
    full_ukts_pack = None

    for var in ABLATION_VARIANTS:
        tv = time.perf_counter()
        cfg = base_cfg.as_ablation(var)
        summary, m_ukts, pack = evaluate_variant_multi_fold(cfg, ukts_data, roul_tuple, n_eval_folds=3, seed=13)
        ablation_results[var] = summary
        if var == "full":
            full_ukts_model, full_ukts_pack = m_ukts, pack
        print(
            f"  [Ablation {var:28s}] Spatial_nMAE={summary['spatial_nmae']:.3f} Prof_nMAE={summary['profile_nmae']:.3f} "
            f"JSD={summary['jsd']:.4f} CRPS={summary['crps']:.3f} MCE={summary['mce_pct']:.1f}% "
            f"PCI={summary['pci_pct'] if summary['pci_pct'] is not None else -1:.2f}% "
            f"Drift={summary['drift_100y_pct']:.3f}% ({time.perf_counter()-tv:.1f}s)"
        )

    print("  Running Table VIII robustness & resolution transfer protocol...")
    robust_results = run_table8_robustness(full_ukts_model, full_ukts_pack, seed=13)
    for cond, r in robust_results.items():
        print(
            f"  [Robust {cond:16s}] RelMAE={r['rel_mae']:.3f} PICP95={r['picp_95']:.1f}% "
            f"PCI={r['pci_pct']:.2f}% JSD={r['jsd']:.4f} rt={r['runtime_ms_per_tile']:.1f}ms"
        )

    print("  Running Sec. VI.E sensitivity sweep over K in {2, 3, 5, 7, 9}...")
    sens_results: dict[str, dict[str, float]] = {}
    for k_val in (2, 3, 5, 7, 9):
        cfg_k = copy.deepcopy(base_cfg)
        cfg_k.n_regimes = k_val
        s_k, _, _ = evaluate_variant_multi_fold(cfg_k, ukts_data, roul_tuple, n_eval_folds=2, seed=13)
        sens_results[f"K={k_val}"] = s_k
        print(f"    K={k_val}: Spatial_nMAE={s_k['spatial_nmae']:.3f}, Prof_nMAE={s_k['profile_nmae']:.3f}, JSD={s_k['jsd']:.4f}")

    payload = {
        "ablations": ablation_results,
        "robustness": robust_results,
        "sensitivity_K": sens_results,
        "elapsed_s": time.perf_counter() - t0,
    }
    out_path = RESULTS / "stage_c_ablations_robustness.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"=== Stage C COMPLETE in {payload['elapsed_s']:.1f}s -> {out_path} ===")


if __name__ == "__main__":
    main()
