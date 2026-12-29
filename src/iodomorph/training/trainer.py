"""Two-stage training pipeline (Sec. IV.C & Table II).

Implements:
- Stage 1: Synthetic operator pretraining
- Stage 2: Multi-source joint AdamW fine-tuning with cosine schedule + warmup
- Equivariant horizontal spatial augmentations (rotations/reflections transforming
  directional topo_grad consistently; depth is NEVER reversed)
- Mixed precision for neural layers with FP32 projection and isotope ratio
- Composite validation score (normalized MAE + CRPS + pre-projection MCE) with early stopping
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from ..config import TrainConfig
from ..constants import ObservationSource
from ..data.sampler import SourceBalancedDataLoader
from ..data.schema import FieldSample
from ..models.iodomorph import IodoMORPH, IodoMORPHOutput
from .losses import compute_baseline_loss, compute_iodomorph_loss

SOURCE_TO_ID: dict[ObservationSource, int] = {
    ObservationSource.UKTS: 0,
    ObservationSource.BGS: 1,
    ObservationSource.FOREST_PROFILE: 2,
    ObservationSource.INCUBATION: 3,
    ObservationSource.SYNTHETIC: 4,
    ObservationSource.ISOTOPE_SCENARIO: 5,
}


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_equivariant_spatial_augmentation(
    sample: FieldSample,
    rng: np.random.Generator,
) -> FieldSample:
    """Apply random horizontal rotation (0/90/180/270) or reflection, transforming topo_grad consistently.

    Depth axis z is NEVER reversed (Sec. IV.C).
    """
    k_rot = int(rng.integers(0, 4))
    flip_h = bool(rng.integers(0, 2))
    if k_rot == 0 and not flip_h:
        return sample

    def _xform_hw(t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        out = t
        if k_rot > 0:
            out = torch.rot90(out, k=k_rot, dims=(-2, -1))
        if flip_h:
            out = torch.flip(out, dims=(-1,))
        return out.contiguous()

    def _xform_grad(g: torch.Tensor | None) -> torch.Tensor | None:
        """Transform vector field (gx, gy) covariantly under rot90(k) and horizontal flip."""
        if g is None:
            return None
        gx, gy = g[0], g[1]
        if k_rot > 0:
            gx = torch.rot90(gx, k=k_rot, dims=(-2, -1))
            gy = torch.rot90(gy, k=k_rot, dims=(-2, -1))
            # rot90 CCW in (y, x) image coords: (gx, gy) -> (gy, -gx) per 90 deg step
            for _ in range(k_rot):
                gx, gy = gy, -gx
        if flip_h:
            gx = -torch.flip(gx, dims=(-1,))
            gy = torch.flip(gy, dims=(-1,))
        return torch.stack([gx, gy], dim=0).contiguous()

    return FieldSample(
        state_t=_xform_hw(sample.state_t),
        forcing=_xform_hw(sample.forcing),
        volumes=_xform_hw(sample.volumes),
        dt_days=sample.dt_days,
        evidence_tier=sample.evidence_tier,
        source=sample.source,
        state_next=_xform_hw(sample.state_next),
        total_i_target=_xform_hw(sample.total_i_target),
        total_i_mask=_xform_hw(sample.total_i_mask),
        total_i_censored=_xform_hw(sample.total_i_censored),
        species_target=_xform_hw(sample.species_target),
        species_mask=_xform_hw(sample.species_mask),
        forcing_mask=_xform_hw(sample.forcing_mask),
        obs_info_field=_xform_hw(sample.obs_info_field),
        topo_grad=_xform_grad(sample.topo_grad),
        canopy_extra=_xform_hw(sample.canopy_extra),
        z_coords=sample.z_coords,
        dz=sample.dz,
        t_days=sample.t_days,
        deposition_target=sample.deposition_target,
        weathering_target=sample.weathering_target,
        leaching_target=sample.leaching_target,
        volatilization_target=sample.volatilization_target,
        lateral_export_target=sample.lateral_export_target,
        state_t_129=_xform_hw(sample.state_t_129),
        state_next_129=_xform_hw(sample.state_next_129),
        external_source_129=_xform_hw(sample.external_source_129),
        isotope_ratio_target=sample.isotope_ratio_target,
        group_id=sample.group_id,
        regime_tag=sample.regime_tag,
        is_digitized=sample.is_digitized,
        true_tau_days=sample.true_tau_days,
    )


def forward_sample_iodomorph(
    model: IodoMORPH,
    sample: FieldSample,
    device: torch.device,
    n_samples: int | None = None,
    zero_net_forcing: bool = False,
    static_equilibrium: bool = False,
) -> IodoMORPHOutput:
    """Run IodoMORPH on a single FieldSample with proper batch dimension and device placement."""
    s_id = torch.tensor([SOURCE_TO_ID.get(sample.source, 0)], dtype=torch.long, device=device)
    t_vec = torch.tensor([float(sample.t_days)], dtype=torch.float32, device=device)
    return model(
        state_t=sample.state_t.unsqueeze(0).to(device),
        forcing=sample.forcing.unsqueeze(0).to(device),
        volumes=sample.volumes.unsqueeze(0).to(device),
        dt_days=sample.dt_days,
        forcing_mask=sample.forcing_mask.unsqueeze(0).to(device) if sample.forcing_mask is not None else None,
        obs_info_field=sample.obs_info_field.unsqueeze(0).to(device) if sample.obs_info_field is not None else None,
        source_id=s_id,
        topo_grad=sample.topo_grad.unsqueeze(0).to(device) if sample.topo_grad is not None else None,
        canopy_extra=sample.canopy_extra.unsqueeze(0).to(device) if sample.canopy_extra is not None else None,
        z_coords=sample.z_coords.to(device) if sample.z_coords is not None else None,
        dz=sample.dz.to(device) if sample.dz is not None else None,
        t_days=t_vec,
        n_samples=n_samples,
        state_next_for_fm=sample.state_next.unsqueeze(0).to(device) if (sample.state_next is not None and model.training) else None,
        state_t_129=sample.state_t_129.unsqueeze(0).to(device) if sample.state_t_129 is not None else None,
        external_source_129=sample.external_source_129.unsqueeze(0).to(device) if sample.external_source_129 is not None else None,
        zero_net_forcing=zero_net_forcing,
        static_equilibrium=static_equilibrium,
    )


@dataclass
class TrainHistory:
    train_losses: list[float]
    val_scores: list[float]
    best_epoch: int
    best_val_score: float


class IodoMORPHTrainer:
    """Trainer implementing Section IV.C (pretrain + multi-source fine-tune + early stopping)."""

    def __init__(self, config: TrainConfig | None = None) -> None:
        self.cfg = config or TrainConfig()
        self.device = torch.device(self.cfg.device)

    def _build_scheduler(self, optimizer: torch.optim.Optimizer, total_epochs: int) -> torch.optim.lr_scheduler.LambdaLR:
        warmup = min(self.cfg.warmup_epochs, max(1, total_epochs // 5))
        min_ratio = self.cfg.min_lr / max(self.cfg.lr, 1e-12)

        def lr_lambda(epoch: int) -> float:
            if epoch < warmup:
                return float(epoch + 1) / float(max(1, warmup))
            progress = float(epoch - warmup) / float(max(1, total_epochs - warmup))
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            return min_ratio + (1.0 - min_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    @torch.no_grad()
    def evaluate_validation_score(
        self,
        model: IodoMORPH,
        val_samples: list[FieldSample],
        n_samples: int = 4,
    ) -> float:
        """Composite validation score combining normalized MAE, CRPS, and pre-projection MCE (Sec. IV.C)."""
        from ..evaluation.metrics import crps_ensemble, mae

        model.eval()
        nmaes, crpss, mces = [], [], []
        for sample in val_samples:
            out = forward_sample_iodomorph(model, sample, self.device, n_samples=n_samples)
            if sample.total_i_target is not None:
                tgt = sample.total_i_target.detach().cpu().numpy()
                pred = out.topsoil_decoded["pred_mean"].squeeze(0).detach().cpu().numpy()
                ens = out.topsoil_decoded["pred_particles"].squeeze(1).detach().cpu().numpy()  # (M, H, W)
                scale = float(np.mean(np.abs(tgt))) + 1e-6
                nmaes.append(mae(tgt, pred) / scale)
                crpss.append(crps_ensemble(tgt, ens) / scale)
            mces.append(float(out.mce.mean().item()) / 100.0)
        return float(np.mean(nmaes) + np.mean(crpss) + 0.25 * np.mean(mces))

    def fit(
        self,
        model: IodoMORPH,
        train_rasters: list[FieldSample],
        val_samples: list[FieldSample],
        site_samples: list[FieldSample] | None = None,
        process_samples: list[FieldSample] | None = None,
        pretrain_samples: list[FieldSample] | None = None,
        cal_samples: list[FieldSample] | None = None,
        seed: int = 13,
    ) -> TrainHistory:
        """Run Stage 1 synthetic pretraining (optional) followed by Stage 2 multi-source fine-tuning."""
        set_global_seed(seed)
        model.to(self.device)
        rng = np.random.default_rng(seed)

        # Stage 1: Synthetic pretraining (if provided and pretrain_epochs > 0)
        if pretrain_samples and self.cfg.pretrain_epochs > 0:
            opt_pre = torch.optim.AdamW(model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
            sched_pre = self._build_scheduler(opt_pre, self.cfg.pretrain_epochs)
            for _ in range(self.cfg.pretrain_epochs):
                model.train()
                order = rng.permutation(len(pretrain_samples))
                for idx in order:
                    s = apply_equivariant_spatial_augmentation(pretrain_samples[int(idx)], rng)
                    opt_pre.zero_grad(set_to_none=True)
                    out = forward_sample_iodomorph(model, s, self.device)
                    loss, _ = compute_iodomorph_loss(out, s, self.cfg.loss_weights, compute_cal_loss=False)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), self.cfg.grad_clip_norm)
                    opt_pre.step()
                sched_pre.step()

        # Stage 2: Joint multi-source optimization with source-balanced sampler
        loader = SourceBalancedDataLoader(
            rasters=train_rasters,
            sites=site_samples,
            processes=process_samples,
            seed=seed,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        scheduler = self._build_scheduler(optimizer, self.cfg.max_epochs)
        use_amp = self.cfg.use_amp and self.device.type == "cuda"
        scaler = torch.amp.GradScaler(enabled=use_amp)

        best_val = float("inf")
        best_epoch = 0
        best_state = copy.deepcopy(model.state_dict())
        patience_counter = 0
        train_losses: list[float] = []
        val_scores: list[float] = []

        for epoch in range(self.cfg.max_epochs):
            model.train()
            ep_losses = []
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                batch_loss = torch.tensor(0.0, device=self.device)
                samples = batch.available_samples()
                for s_raw in samples:
                    s = apply_equivariant_spatial_augmentation(s_raw, rng)
                    with torch.amp.autocast(device_type=self.device.type, enabled=use_amp):
                        out = forward_sample_iodomorph(model, s, self.device)
                        loss_s, _ = compute_iodomorph_loss(out, s, self.cfg.loss_weights, compute_cal_loss=False)
                    batch_loss = batch_loss + loss_s / float(len(samples))

                # Optional calibration loss strictly on held-out calibration subset (never test region)
                if cal_samples:
                    c_sample = cal_samples[int(rng.integers(0, len(cal_samples)))]
                    out_c = forward_sample_iodomorph(model, c_sample, self.device)
                    loss_c, _ = compute_iodomorph_loss(out_c, c_sample, self.cfg.loss_weights, compute_cal_loss=True)
                    batch_loss = batch_loss + self.cfg.loss_weights.cal * loss_c

                scaler.scale(batch_loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), self.cfg.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                ep_losses.append(float(batch_loss.detach().item()))

            scheduler.step()
            train_losses.append(float(np.mean(ep_losses)))

            val_score = self.evaluate_validation_score(model, val_samples) if val_samples else train_losses[-1]
            val_scores.append(val_score)

            if val_score < best_val - 1e-6:
                best_val = val_score
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.cfg.patience:
                    break

        model.load_state_dict(best_state)
        return TrainHistory(
            train_losses=train_losses,
            val_scores=val_scores,
            best_epoch=best_epoch,
            best_val_score=best_val,
        )


def train_neural_baseline(
    model: nn.Module,
    train_samples: list[FieldSample],
    val_samples: list[FieldSample],
    epochs: int = 20,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    grad_clip_norm: float = 1.0,
    seed: int = 13,
    device: str = "cpu",
) -> list[float]:
    """Train any PyTorch baseline from Table I under the identical optimization budget."""
    set_global_seed(seed)
    dev = torch.device(device)
    model.to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return []  # e.g., MechanisticFVBaseline has no neural parameters

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        ep_l = []
        for idx in rng.permutation(len(train_samples)):
            s = train_samples[int(idx)]
            opt.zero_grad(set_to_none=True)
            out = model(
                state_t=s.state_t.unsqueeze(0).to(dev),
                forcing=s.forcing.unsqueeze(0).to(dev),
                volumes=s.volumes.unsqueeze(0).to(dev),
                dt_days=s.dt_days,
                forcing_mask=s.forcing_mask.unsqueeze(0).to(dev) if s.forcing_mask is not None else None,
            )
            loss = compute_baseline_loss(out, s)
            loss.backward()
            nn.utils.clip_grad_norm_(params, grad_clip_norm)
            opt.step()
            ep_l.append(float(loss.detach().item()))
        losses.append(float(np.mean(ep_l)))

        if val_samples:
            model.eval()
            with torch.no_grad():
                v_l = []
                for vs in val_samples:
                    vout = model(
                        state_t=vs.state_t.unsqueeze(0).to(dev),
                        forcing=vs.forcing.unsqueeze(0).to(dev),
                        volumes=vs.volumes.unsqueeze(0).to(dev),
                        dt_days=vs.dt_days,
                    )
                    v_l.append(float(compute_baseline_loss(vout, vs).item()))
                v_mean = float(np.mean(v_l))
                if v_mean < best_val:
                    best_val = v_mean
                    best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return losses
