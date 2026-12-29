"""Leakage-controlled splitting and train-only scaling (Sec. IV.A & V.B-C).

Implements:
- 5-fold geographically contiguous spatial block splits (60/20/20 train/val/test)
  with >= 2-cell buffer zones removed around outer split boundaries.
- Coast-to-interior band holdout split.
- Publication-grouped split (BGS database) and site/soil leave-one-out splits
  (Roulier forest profiles & Shetaya soil incubations).
- Strict train-only scaler (fit exclusively on training indices/pixels).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.ndimage import binary_dilation


@dataclass
class SpatialBlockSplit:
    """Boolean pixel masks for a single leakage-controlled spatial fold."""

    fold_id: int
    train_mask: np.ndarray   # (H, W) bool
    val_mask: np.ndarray     # (H, W) bool
    test_mask: np.ndarray    # (H, W) bool
    buffer_mask: np.ndarray  # (H, W) bool excluded boundary buffer cells


def spatial_block_kfold_splits(
    height: int,
    width: int,
    n_folds: int = 5,
    buffer_cells: int = 2,
    valid_mask: np.ndarray | None = None,
) -> list[SpatialBlockSplit]:
    """Create n_folds geographically contiguous block splits (60/20/20) with buffer zones.

    Partitions the grid into ``n_folds`` contiguous geographic strips/blocks.
    In fold f:
        - test block = block f (20% for 5 folds)
        - val block = block (f + 1) % n_folds (20% for 5 folds)
        - train blocks = remaining blocks (60% for 5 folds)
    All pixels within ``buffer_cells`` (Chebyshev distance) of the test or validation
    boundary are removed from training (and from val wrt test) so no neighboring tiles
    or smoothing kernels leak across split boundaries (Sec. IV.A & Table III).
    """
    if n_folds < 3:
        raise ValueError("n_folds must be >= 3 to form train/val/test partitions.")
    if valid_mask is None:
        valid = np.ones((height, width), dtype=bool)
    else:
        valid = valid_mask.astype(bool)

    # Partition along the longer spatial axis into contiguous geographic blocks
    block_ids = np.zeros((height, width), dtype=np.int64)
    if width >= height:
        edges = np.linspace(0, width, n_folds + 1, dtype=int)
        for b in range(n_folds):
            block_ids[:, edges[b] : edges[b + 1]] = b
    else:
        edges = np.linspace(0, height, n_folds + 1, dtype=int)
        for b in range(n_folds):
            block_ids[edges[b] : edges[b + 1], :] = b

    struct = np.ones((2 * buffer_cells + 1, 2 * buffer_cells + 1), dtype=bool) if buffer_cells > 0 else None

    splits: list[SpatialBlockSplit] = []
    for f in range(n_folds):
        test_raw = (block_ids == f) & valid
        val_raw = (block_ids == ((f + 1) % n_folds)) & valid
        train_raw = (~test_raw) & (~val_raw) & valid

        if struct is not None:
            test_halo = binary_dilation(test_raw, structure=struct) & (~test_raw)
            val_halo = binary_dilation(val_raw, structure=struct) & (~val_raw)
            # Remove buffer around outer test boundary from both train and val,
            # and buffer around val boundary from train
            val_clean = val_raw & (~test_halo)
            train_clean = train_raw & (~test_halo) & (~val_halo)
            buffer_mask = valid & (~test_raw) & (~val_clean) & (~train_clean)
        else:
            val_clean = val_raw
            train_clean = train_raw
            buffer_mask = np.zeros((height, width), dtype=bool)

        splits.append(
            SpatialBlockSplit(
                fold_id=f,
                train_mask=train_clean,
                val_mask=val_clean,
                test_mask=test_raw,
                buffer_mask=buffer_mask,
            )
        )
    return splits


def coast_to_interior_split(
    dist_to_coast: np.ndarray,
    holdout_quantile_range: tuple[float, float] = (0.0, 0.2),
    val_quantile_range: tuple[float, float] = (0.2, 0.4),
    buffer_cells: int = 2,
    valid_mask: np.ndarray | None = None,
) -> SpatialBlockSplit:
    """Hold out distance-to-coast band to test coastal deposition transfer (Sec. V.B)."""
    valid = np.ones_like(dist_to_coast, dtype=bool) if valid_mask is None else valid_mask.astype(bool)
    vals = dist_to_coast[valid]
    t_lo, t_hi = np.quantile(vals, holdout_quantile_range)
    v_lo, v_hi = np.quantile(vals, val_quantile_range)

    test_raw = valid & (dist_to_coast >= t_lo) & (dist_to_coast <= t_hi)
    val_raw = valid & (~test_raw) & (dist_to_coast >= v_lo) & (dist_to_coast <= v_hi)
    train_raw = valid & (~test_raw) & (~val_raw)

    if buffer_cells > 0:
        struct = np.ones((2 * buffer_cells + 1, 2 * buffer_cells + 1), dtype=bool)
        test_halo = binary_dilation(test_raw, structure=struct) & (~test_raw)
        val_halo = binary_dilation(val_raw, structure=struct) & (~val_raw)
        val_clean = val_raw & (~test_halo)
        train_clean = train_raw & (~test_halo) & (~val_halo)
        buffer_mask = valid & (~test_raw) & (~val_clean) & (~train_clean)
    else:
        val_clean = val_raw
        train_clean = train_raw
        buffer_mask = np.zeros_like(valid)

    return SpatialBlockSplit(
        fold_id=0,
        train_mask=train_clean,
        val_mask=val_clean,
        test_mask=test_raw,
        buffer_mask=buffer_mask,
    )


def group_kfold_split(
    group_ids: Sequence[str],
    n_folds: int = 5,
    seed: int = 13,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Publication/source-grouped train/val/test folds (for BGS literature records)."""
    groups = np.asarray(group_ids)
    unique_groups = np.unique(groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_groups)
    n_eff = min(n_folds, len(perm))
    if n_eff < 3:
        raise ValueError(f"Need at least 3 distinct groups for train/val/test, got {len(perm)}.")
    buckets = np.array_split(perm, n_eff)

    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for f in range(n_eff):
        test_g = set(buckets[f].tolist())
        val_g = set(buckets[(f + 1) % n_eff].tolist())
        test_idx = np.where(np.isin(groups, list(test_g)))[0]
        val_idx = np.where(np.isin(groups, list(val_g)))[0]
        train_idx = np.where((~np.isin(groups, list(test_g | val_g))))[0]
        folds.append((train_idx, val_idx, test_idx))
    return folds


def leave_one_group_out_splits(
    group_ids: Sequence[str],
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Leave-one-site-out (French profiles) or leave-one-soil-out (Shetaya incubations)."""
    groups = np.asarray(group_ids)
    unique_groups = sorted(set(groups.tolist()))
    splits = []
    for g in unique_groups:
        test_idx = np.where(groups == g)[0]
        train_idx = np.where(groups != g)[0]
        splits.append((str(g), train_idx, test_idx))
    return splits


class TrainOnlyScaler:
    """Feature scaler estimated strictly on training data to prevent leakage (Sec. V.B)."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.quantiles_: dict[float, np.ndarray] = {}

    def fit(self, x_train: np.ndarray, mask: np.ndarray | None = None) -> "TrainOnlyScaler":
        """Fit channel-wise mean, std, and quantiles on training entries only.

        Expects features on the last axis (..., C).
        """
        arr = np.asarray(x_train, dtype=np.float64)
        n_feat = arr.shape[-1]
        flat = arr.reshape(-1, n_feat)
        if mask is not None:
            m = np.asarray(mask, dtype=bool).reshape(-1)
            flat = flat[m]
        if flat.shape[0] == 0:
            raise ValueError("Cannot fit TrainOnlyScaler on zero training samples.")

        self.mean_ = np.nanmean(flat, axis=0)
        self.std_ = np.nanstd(flat, axis=0)
        self.std_ = np.where(self.std_ < self.eps, 1.0, self.std_)
        for q in (0.05, 0.5, 0.95):
            self.quantiles_[q] = np.nanquantile(flat, q, axis=0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("TrainOnlyScaler must be fit before calling transform.")
        return (np.asarray(x, dtype=np.float64) - self.mean_) / self.std_

    def inverse_transform(self, x_norm: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("TrainOnlyScaler must be fit before calling inverse_transform.")
        return np.asarray(x_norm, dtype=np.float64) * self.std_ + self.mean_
