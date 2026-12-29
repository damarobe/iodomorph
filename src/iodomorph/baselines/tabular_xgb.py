"""XGBoost baseline with engineered spatial neighborhood and lag features (Table I)."""

from __future__ import annotations

import numpy as np
import torch
import xgboost as xgb

from ..constants import NUM_SPECIES
from ..data.schema import FieldSample


def _extract_engineered_features(sample: FieldSample) -> np.ndarray:
    """Extract per-cell features: coordinates (x, y, z), state_t, forcing, 3x3 neighborhood stats, log(dt).

    Returns array of shape (Nz * H * W, F).
    """
    state = sample.state_t.detach().cpu().numpy()       # (5, Nz, H, W)
    forcing = sample.forcing.detach().cpu().numpy()     # (13, Nz, H, W)
    _, nz, height, width = state.shape

    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    zs = (
        sample.z_coords.detach().cpu().numpy().astype(np.float32)
        if sample.z_coords is not None
        else np.linspace(0.0, 1.0, nz, dtype=np.float32)
    )
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")  # (Nz, H, W)

    # 3x3 spatial neighborhood mean and std of total iodine and key soil covariates
    tot_i = state.sum(axis=0)  # (Nz, H, W)
    pad = np.pad(tot_i, ((0, 0), (1, 1), (1, 1)), mode="edge")
    nbr_stack = np.stack(
        [pad[:, dy : dy + height, dx : dx + width] for dy in range(3) for dx in range(3)],
        axis=0,
    )
    nbr_mean = nbr_stack.mean(axis=0)
    nbr_std = nbr_stack.std(axis=0)

    dt_feat = np.full((nz, height, width), np.log1p(max(sample.dt_days, 0.0)), dtype=np.float32)

    feats = np.concatenate(
        [
            xx[None],
            yy[None],
            zz[None],
            dt_feat[None],
            nbr_mean[None],
            nbr_std[None],
            np.log1p(np.clip(state, 0.0, None)),
            forcing,
        ],
        axis=0,
    )  # (F, Nz, H, W)
    return feats.reshape(feats.shape[0], -1).T.astype(np.float32)


class XGBoostIodineBaseline:
    """Gradient-boosted trees baseline (1000 trees, depth 6, eta=0.03, early stopping)."""

    def __init__(
        self,
        n_estimators: int = 1000,
        max_depth: int = 6,
        learning_rate: float = 0.03,
        early_stopping_rounds: int = 25,
        seed: int = 13,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.early_stopping_rounds = early_stopping_rounds
        self.seed = seed
        self.models_: list[xgb.XGBRegressor] = []
        self.log_resid_std_: np.ndarray = np.full(NUM_SPECIES, 0.25, dtype=np.float32)

    def fit(
        self,
        train_samples: list[FieldSample],
        val_samples: list[FieldSample] | None = None,
    ) -> "XGBoostIodineBaseline":
        x_tr = np.concatenate([_extract_engineered_features(s) for s in train_samples], axis=0)
        y_tr = np.concatenate(
            [s.state_next.detach().cpu().numpy().reshape(NUM_SPECIES, -1).T for s in train_samples],
            axis=0,
        )
        y_tr_log = np.log(np.clip(y_tr, 1e-6, None))

        has_val = val_samples is not None and len(val_samples) > 0
        if has_val:
            x_va = np.concatenate([_extract_engineered_features(s) for s in val_samples], axis=0)
            y_va = np.concatenate(
                [s.state_next.detach().cpu().numpy().reshape(NUM_SPECIES, -1).T for s in val_samples],
                axis=0,
            )
            y_va_log = np.log(np.clip(y_va, 1e-6, None))

        self.models_ = []
        resid_stds = []
        for s_idx in range(NUM_SPECIES):
            reg = xgb.XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.seed + s_idx,
                n_jobs=2,
                early_stopping_rounds=self.early_stopping_rounds if has_val else None,
            )
            if has_val:
                reg.fit(x_tr, y_tr_log[:, s_idx], eval_set=[(x_va, y_va_log[:, s_idx])], verbose=False)
                pred_va = reg.predict(x_va)
                resid_stds.append(float(np.std(y_va_log[:, s_idx] - pred_va)) + 1e-3)
            else:
                reg.fit(x_tr, y_tr_log[:, s_idx], verbose=False)
                pred_tr = reg.predict(x_tr)
                resid_stds.append(float(np.std(y_tr_log[:, s_idx] - pred_tr)) + 1e-3)
            self.models_.append(reg)

        self.log_resid_std_ = np.asarray(resid_stds, dtype=np.float32)
        return self

    def predict_sample(self, sample: FieldSample) -> dict[str, torch.Tensor]:
        if not self.models_:
            raise RuntimeError("XGBoostIodineBaseline must be fit before prediction.")
        _, nz, height, width = sample.state_t.shape
        x_feat = _extract_engineered_features(sample)
        preds_log = np.stack([m.predict(x_feat) for m in self.models_], axis=0)  # (5, N)
        preds = np.exp(np.clip(preds_log, -15.0, 10.0)).reshape(1, NUM_SPECIES, nz, height, width)
        state_mean = torch.from_numpy(preds.astype(np.float32))
        top_idx = 1 if nz > 1 else 0
        top_pred = state_mean[:, :, top_idx].sum(dim=1)  # (1, H, W)
        sigma = torch.full_like(top_pred, float(self.log_resid_std_.mean()))
        return {
            "state_mean": state_mean,
            "topsoil_pred": top_pred,
            "topsoil_mu_log": torch.log(top_pred.clamp_min(1e-6)),
            "topsoil_sigma_log": sigma,
            "topsoil_nu": torch.full_like(top_pred, 20.0),
        }
