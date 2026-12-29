"""Harmonized observation and field data schemas (Sec. V.E)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from ..constants import EvidenceTier, ObservationSource


@dataclass
class ObservationRecord:
    """Single harmonized observation D_n = {r_n, z_n, t_n, y_n, m_n, q_n, d_n} (Eq. 29/Sec. V.E).

    Values below detection limit (BDL) are retained as censored observations via
    ``is_censored`` and ``detection_limit`` rather than substituted with half the DL.
    """

    r: tuple[float, float]                  # Horizontal position (x, y)
    z: float                                # Depth (m) or canopy stratum (< 0 for canopy)
    t: float                                # Time (days)
    y: np.ndarray                           # Measured variable vector (e.g., total I, species, ratio)
    mask: np.ndarray                        # Presence mask m_n in {0, 1}
    quality: np.ndarray                     # Quality / detection metadata q_n
    source: ObservationSource               # Source identity d_n
    evidence_tier: EvidenceTier             # Audit evidence tier (Table III)
    is_censored: np.ndarray | None = None   # Boolean mask for left-censored BDL entries
    detection_limit: np.ndarray | None = None
    z_interval: tuple[float, float] | None = None  # Depth support [z_top, z_bot]
    group_id: str = "default"               # Publication / site / soil ID for leakage control
    is_digitized: bool = False              # Excluded from headline metrics until verified (Sec. V.C)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PointObservationBatch:
    """Batched irregular point observations for kernel splatting and support-aware decoding."""

    coords: torch.Tensor            # (B, N_pts, 4): [x_norm, y_norm, z_m, t_days]
    values: torch.Tensor            # (B, N_pts, D_y)
    obs_mask: torch.Tensor          # (B, N_pts, D_y) binary presence mask
    quality: torch.Tensor           # (B, N_pts, D_q) quality/uncertainty metadata
    source_id: torch.Tensor         # (B, N_pts) integer source index
    valid_point: torch.Tensor       # (B, N_pts) boolean mask for padded points
    is_censored: torch.Tensor | None = None      # (B, N_pts, D_y) left-censored BDL flag
    detection_limit: torch.Tensor | None = None  # (B, N_pts, D_y)
    z_bounds: torch.Tensor | None = None         # (B, N_pts, 2) [z_top, z_bot]


@dataclass
class FieldSample:
    """Harmonized space-depth-time sample for operator training and evaluation.

    All tensors have leading batch dimension when batched, or no batch dimension
    when stored individually in a dataset.
    """

    state_t: torch.Tensor                       # (5, Nz, H, W) current iodine state (or sparse masked)
    forcing: torch.Tensor                       # (13, Nz, H, W) environmental forcing u
    volumes: torch.Tensor                       # (1, Nz, H, W) finite-volume cell volumes V_j
    dt_days: float                              # Forecast horizon Delta t (days)
    evidence_tier: EvidenceTier
    source: ObservationSource

    # Optional dense / sparse supervision targets (None when unavailable => no pseudo-labels!)
    state_next: torch.Tensor | None = None          # (5, Nz, H, W) target field at t + dt
    total_i_target: torch.Tensor | None = None      # (H, W) or (Nz, H, W) total-I target
    total_i_mask: torch.Tensor | None = None        # binary mask of observed pixels/cells
    total_i_censored: torch.Tensor | None = None    # binary mask of BDL targets
    species_target: torch.Tensor | None = None      # (5, Nz, H, W) species fractions
    species_mask: torch.Tensor | None = None        # binary mask where species are observed
    forcing_mask: torch.Tensor | None = None        # (13, Nz, H, W) observed forcing mask
    obs_info_field: torch.Tensor | None = None      # (1, Nz, H, W) observation density/confidence a_0

    # Auxiliary physical fields
    topo_grad: torch.Tensor | None = None           # (2, H, W) hydraulic/topographic gradient
    canopy_extra: torch.Tensor | None = None        # (2, H, W) [LAI, phenology]
    z_coords: torch.Tensor | None = None            # (Nz,) layer midpoint depths (m)
    dz: torch.Tensor | None = None                  # (Nz,) layer thicknesses (m)
    t_days: float = 0.0

    # Budget / boundary flux supervision (when known, e.g., synthetic or instrumented sites)
    deposition_target: float | None = None
    weathering_target: float | None = None
    leaching_target: float | None = None
    volatilization_target: float | None = None
    lateral_export_target: float | None = None

    # Dual-isotope fields (129I)
    state_t_129: torch.Tensor | None = None         # (5, Nz, H, W)
    state_next_129: torch.Tensor | None = None      # (5, Nz, H, W)
    external_source_129: torch.Tensor | None = None # (5, Nz, H, W)
    isotope_ratio_target: float | None = None       # scalar 129I / 127I ratio

    # Audit metadata
    group_id: str = "default"
    regime_tag: str = "standard"
    is_digitized: bool = False
    true_tau_days: float | None = None              # Known slow-mode time scale (synthetic only)
