"""Stage A1: Real UKTS 500-m 5-fold contiguous geographic block benchmark with per-fold checkpointing."""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_t1_t2_t3_real import (
    DEVICE,
    RESULTS,
    _calibrate_sigma_scale,
    _pack_ukts_batch,
    build_real_ukts_tiles,
    make_study_iodomorph_config,
)
from iodomorph.baselines.factory import build_baseline
from iodomorph.evaluation.metrics import (
    crps_ensemble,
    crps_gaussian,
    mae,
    nmae,
    picp_and_mpiw,
    r2_score,
    rmse,
    semivariogram_error,
    ssim_2d,
    student_t_nll_np,
)
from iodomorph.models.decoders import SupportAwareProbabilisticDecoders
from iodomorph.models.iodomorph import IodoMORPH
from iodomorph.physics.simulator import MechanisticFVSimulator
from iodomorph.training.trainer import set_global_seed


def main() -> None:
    t0_all = time.perf_counter()
    print("=== Stage A1: Real UKTS 500-m 5-Fold Geographic Block Benchmark ===")
    ukts_data = build_real_ukts_tiles(tile_size=8, tiles_per_block=24, n_folds=5, buffer_cells=2, seed=13)
    tiles = ukts_data["tiles"]
    n_folds = ukts_data["n_folds"]
    epochs = 26
    batch_size = 12
    seed = 13

    methods = [
        "XGBoost",
        "GRU-D",
        "Transformer",
        "FNO",
        "DeepONet",
        "Koopman AE",
        "KNO",
        "PINO",
        "Mechanistic FV",
        "IodoMORPH",
    ]
    out_path = RESULTS / "a1_ukts.json"
    per_method_folds: dict[str, list[dict[str, float]]] = {m: [] for m in methods}

    for fold in range(n_folds):
        val_block = (fold + 1) % n_folds
        test_tiles = [t for t in tiles if t["block_id"] == fold]
        val_tiles = [t for t in tiles if t["block_id"] == val_block]
        train_tiles = [t for t in tiles if t["block_id"] not in (fold, val_block)]

        train_I_vals = np.concatenate([t["target_I"].ravel() for t in train_tiles])
        prior_i = float(np.median(train_I_vals))
        f_tr_all = np.stack([t["forcing"] for t in train_tiles], axis=0)
        f_mean = f_tr_all.mean(axis=(0, 2, 3, 4), keepdims=True)
        f_std = f_tr_all.std(axis=(0, 2, 3, 4), keepdims=True) + 1e-6

        st_va, u_va, v_va, tg_va, y_va, a_va, dz = _pack_ukts_batch(val_tiles, prior_i, f_mean, f_std)
        st_te, u_te, v_te, tg_te, y_te, a_te, _ = _pack_ukts_batch(test_tiles, prior_i, f_mean, f_std)
        y_va_np, y_te_np = y_va.numpy(), y_te.numpy()

        print(f"  [T1 UKTS Fold {fold+1}/{n_folds}] prior_I={prior_i:.2f}")

        for m_name in methods:
            set_global_seed(seed + fold * 17)
            t0 = time.perf_counter()

            if m_name == "XGBoost":
                def _xgb_feats(t_list):
                    xs, ys = [], []
                    for t in t_list:
                        cov = t["raw_cov"]
                        h, w = cov.shape[1:]
                        pad = np.pad(cov, ((0, 0), (1, 1), (1, 1)), mode="edge")
                        nbr_mean = sum(pad[:, dy : dy + h, dx : dx + w] for dy in range(3) for dx in range(3)) / 9.0
                        xs.append(np.concatenate([cov, nbr_mean], axis=0).reshape(-1, h * w).T)
                        ys.append(t["target_I"].ravel())
                    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

                x_tr, y_tr_f = _xgb_feats(train_tiles)
                x_va_f, y_va_f = _xgb_feats(val_tiles)
                x_te_f, _ = _xgb_feats(test_tiles)
                reg = xgb.XGBRegressor(
                    n_estimators=400, max_depth=6, learning_rate=0.03,
                    subsample=0.8, colsample_bytree=0.8, random_state=seed + fold,
                    early_stopping_rounds=25, n_jobs=4,
                )
                reg.fit(x_tr, np.log(np.clip(y_tr_f, 1e-4, None)), eval_set=[(x_va_f, np.log(np.clip(y_va_f, 1e-4, None)))], verbose=False)
                mu_va = reg.predict(x_va_f)
                mu_te = reg.predict(x_te_f)
                r_std = float(np.std(np.log(np.clip(y_va_f, 1e-4, None)) - mu_va)) + 1e-3
                c_cal = _calibrate_sigma_scale(y_va_f, mu_va, np.full_like(mu_va, r_std), np.full_like(mu_va, 25.0))
                pred_te = np.exp(mu_te).reshape(y_te_np.shape)
                mu_te_r = mu_te.reshape(y_te_np.shape)
                sig_te_r = np.full_like(mu_te_r, r_std * c_cal)
                nu_te_r = np.full_like(mu_te_r, 25.0)
                crps_val = crps_gaussian(y_te_np, pred_te, pred_te * (r_std * c_cal))
                picp, _ = picp_and_mpiw(y_te_np, mu_te_r, sig_te_r, nu=nu_te_r)
                nll_val = student_t_nll_np(y_te_np, mu_te_r, sig_te_r, nu=nu_te_r)
                mce_v, pci_v = None, None

            elif m_name == "Mechanistic FV":
                sim = MechanisticFVSimulator()
                res_va = sim.step(st_va, u_va, v_va, dt_days=365.25 * 5.0, topo_grad=tg_va)
                res_te = sim.step(st_te, u_te, v_te, dt_days=365.25 * 5.0, topo_grad=tg_te)
                pred_va = res_va.state[:, :, 1].sum(dim=1).numpy()
                pred_te = res_te.state[:, :, 1].sum(dim=1).numpy()
                mu_va = np.log(np.clip(pred_va, 1e-4, None))
                mu_te_r = np.log(np.clip(pred_te, 1e-4, None))
                r_std = float(np.std(np.log(np.clip(y_va_np, 1e-4, None)) - mu_va)) + 1e-3
                c_cal = _calibrate_sigma_scale(y_va_np, mu_va, np.full_like(mu_va, r_std), np.full_like(mu_va, 25.0))
                sig_te_r = np.full_like(mu_te_r, r_std * c_cal)
                nu_te_r = np.full_like(mu_te_r, 25.0)
                crps_val = crps_gaussian(y_te_np, pred_te, pred_te * (r_std * c_cal))
                picp, _ = picp_and_mpiw(y_te_np, mu_te_r, sig_te_r, nu=nu_te_r)
                nll_val = student_t_nll_np(y_te_np, mu_te_r, sig_te_r, nu=nu_te_r)
                mce_v, pci_v = 0.0, 0.0

            elif m_name == "IodoMORPH":
                cfg = make_study_iodomorph_config()
                model = IodoMORPH(cfg).to(DEVICE)
                opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
                best_vl, best_sd = 1e9, copy.deepcopy(model.state_dict())
                rng_ep = np.random.default_rng(seed + fold)

                for ep in range(epochs):
                    model.train()
                    perm = rng_ep.permutation(len(train_tiles))
                    for bi in range(0, len(perm), batch_size):
                        sub = [train_tiles[int(i)] for i in perm[bi : bi + batch_size]]
                        st_b, u_b, v_b, tg_b, y_b, a_b, _ = _pack_ukts_batch(sub, prior_i, f_mean, f_std)
                        opt.zero_grad(set_to_none=True)
                        out = model(
                            state_t=st_b, forcing=u_b, volumes=v_b, dt_days=365.25,
                            obs_info_field=a_b, topo_grad=tg_b, dz=dz, n_samples=1,
                            static_equilibrium=True,
                        )
                        l_obs = SupportAwareProbabilisticDecoders.concentration_nll(
                            y_b, out.topsoil_decoded["mu_log"], out.topsoil_decoded["sigma_log"], out.topsoil_decoded["nu"]
                        )
                        l_l1 = F.smooth_l1_loss(
                            torch.log(out.topsoil_decoded["pred_mean"].clamp_min(1e-4)),
                            torch.log(y_b.clamp_min(1e-4)),
                        )
                        loss = (
                            1.0 * l_obs
                            + 2.5 * l_l1
                            + 0.15 * out.aux_losses["fm"]
                            + 0.15 * out.aux_losses["cons"]
                            + 0.05 * out.aux_losses["reg"]
                            + 0.05 * out.aux_losses["koopman"]
                        )
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    sched.step()

                    if (ep + 1) % 3 == 0 or ep == epochs - 1:
                        model.eval()
                        with torch.no_grad():
                            vo = model(
                                state_t=st_va, forcing=u_va, volumes=v_va, dt_days=365.25,
                                obs_info_field=a_va, topo_grad=tg_va, dz=dz, n_samples=2,
                                static_equilibrium=True,
                            )
                            vl = float(F.l1_loss(vo.topsoil_decoded["pred_mean"], y_va).item())
                        if vl < best_vl:
                            best_vl, best_sd = vl, copy.deepcopy(model.state_dict())

                model.load_state_dict(best_sd)
                model.eval()
                with torch.no_grad():
                    vo = model(
                        state_t=st_va, forcing=u_va, volumes=v_va, dt_days=365.25,
                        obs_info_field=a_va, topo_grad=tg_va, dz=dz, n_samples=4,
                        static_equilibrium=True,
                    )
                    c_cal = _calibrate_sigma_scale(
                        y_va_np,
                        vo.topsoil_decoded["mu_log"].numpy(),
                        vo.topsoil_decoded["sigma_log"].numpy(),
                        vo.topsoil_decoded["nu"].numpy(),
                    )
                    to = model(
                        state_t=st_te, forcing=u_te, volumes=v_te, dt_days=365.25,
                        obs_info_field=a_te, topo_grad=tg_te, dz=dz, n_samples=6,
                        static_equilibrium=True,
                    )
                pred_te = to.topsoil_decoded["pred_mean"].numpy()
                ens_te = to.topsoil_decoded["pred_particles"].numpy()
                mu_te_r = to.topsoil_decoded["mu_log"].numpy()
                sig_te_r = to.topsoil_decoded["sigma_log"].numpy() * c_cal
                nu_te_r = to.topsoil_decoded["nu"].numpy()
                rng_crps = np.random.default_rng(seed + fold)
                draws = np.exp(mu_te_r[None] + sig_te_r[None] * rng_crps.standard_normal((16, *mu_te_r.shape)))
                crps_val = crps_ensemble(y_te_np, 0.5 * ens_te.mean(axis=0)[None] + 0.5 * draws)
                picp, _ = picp_and_mpiw(y_te_np, mu_te_r, sig_te_r, nu=nu_te_r)
                nll_val = student_t_nll_np(y_te_np, mu_te_r, sig_te_r, nu=nu_te_r)
                mce_v = float(to.mce.mean().item())
                pci_v = 100.0 * float(to.pci.mean().item())

            else:
                key = m_name.lower().replace("-", "_").replace(" ", "_")
                model = build_baseline(key, compact=True).to(DEVICE)
                opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
                best_vl, best_sd = 1e9, copy.deepcopy(model.state_dict())
                rng_ep = np.random.default_rng(seed + fold)

                for ep in range(epochs):
                    model.train()
                    perm = rng_ep.permutation(len(train_tiles))
                    for bi in range(0, len(perm), batch_size):
                        sub = [train_tiles[int(i)] for i in perm[bi : bi + batch_size]]
                        st_b, u_b, v_b, tg_b, y_b, _, _ = _pack_ukts_batch(sub, prior_i, f_mean, f_std)
                        opt.zero_grad(set_to_none=True)
                        out = model(state_t=st_b, forcing=u_b, volumes=v_b, dt_days=365.25)
                        l_obs = SupportAwareProbabilisticDecoders.concentration_nll(
                            y_b, out["topsoil_mu_log"], out["topsoil_sigma_log"], out["topsoil_nu"]
                        )
                        l_l1 = F.smooth_l1_loss(
                            torch.log(out["topsoil_pred"].clamp_min(1e-4)),
                            torch.log(y_b.clamp_min(1e-4)),
                        )
                        loss = 1.0 * l_obs + 2.5 * l_l1
                        for k_aux, v_aux in out.get("aux_losses", {}).items():
                            loss = loss + (0.25 if k_aux == "cons" else 0.05) * v_aux.float()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    sched.step()

                    if (ep + 1) % 3 == 0 or ep == epochs - 1:
                        model.eval()
                        with torch.no_grad():
                            vo = model(state_t=st_va, forcing=u_va, volumes=v_va, dt_days=365.25)
                            vl = float(F.l1_loss(vo["topsoil_pred"], y_va).item())
                        if vl < best_vl:
                            best_vl, best_sd = vl, copy.deepcopy(model.state_dict())

                model.load_state_dict(best_sd)
                model.eval()
                with torch.no_grad():
                    vo = model(state_t=st_va, forcing=u_va, volumes=v_va, dt_days=365.25)
                    c_cal = _calibrate_sigma_scale(
                        y_va_np, vo["topsoil_mu_log"].numpy(), vo["topsoil_sigma_log"].numpy(), vo["topsoil_nu"].numpy()
                    )
                    to = model(state_t=st_te, forcing=u_te, volumes=v_te, dt_days=365.25)
                pred_te = to["topsoil_pred"].numpy()
                mu_te_r = to["topsoil_mu_log"].numpy()
                sig_te_r = to["topsoil_sigma_log"].numpy() * c_cal
                nu_te_r = to["topsoil_nu"].numpy()
                rng_crps = np.random.default_rng(seed + fold)
                draws = np.exp(mu_te_r[None] + sig_te_r[None] * rng_crps.standard_normal((16, *mu_te_r.shape)))
                crps_val = crps_ensemble(y_te_np, draws)
                picp, _ = picp_and_mpiw(y_te_np, mu_te_r, sig_te_r, nu=nu_te_r)
                nll_val = student_t_nll_np(y_te_np, mu_te_r, sig_te_r, nu=nu_te_r)
                mce_v, pci_v = None, None

            fm = {
                "ukts_mae": mae(y_te_np, pred_te),
                "ukts_rmse": rmse(y_te_np, pred_te),
                "ukts_r2": r2_score(y_te_np, pred_te),
                "ukts_nmae": nmae(y_te_np, pred_te),
                "crps": crps_val,
                "picp_95": picp,
                "nll": nll_val,
                "ssim": float(np.mean([ssim_2d(y_te_np[i], pred_te[i]) for i in range(len(test_tiles))])),
                "semivariogram_err": float(np.mean([semivariogram_error(y_te_np[i], pred_te[i]) for i in range(len(test_tiles))])),
                "mce_pct": mce_v,
                "pci_pct": pci_v,
                "time_s": time.perf_counter() - t0,
            }
            per_method_folds[m_name].append(fm)
            print(
                f"    {m_name:15s}: MAE={fm['ukts_mae']:.3f} R2={fm['ukts_r2']:.3f} "
                f"CRPS={fm['crps']:.3f} PICP95={fm['picp_95']:.1f}% NLL={fm['nll']:.3f} ({fm['time_s']:.1f}s)"
            )

        # Checkpoint after every fold
        out_path.write_text(
            json.dumps(
                {
                    "evidence_tier": "open_gridded_observation (BGS UKTS 500-m GeoTIFFs, 5 contiguous folds w/ >=4km buffer)",
                    "completed_folds": fold + 1,
                    "t1_ukts": per_method_folds,
                    "elapsed_s": time.perf_counter() - t0_all,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(f"=== Stage A1 COMPLETE in {time.perf_counter()-t0_all:.1f}s -> {out_path} ===")


if __name__ == "__main__":
    main()
