"""Configuration dataclasses for IodoMORPH, training, ablations, and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .constants import NUM_FORCING, NUM_SPECIES


@dataclass
class IodoMORPHConfig:
    """Architecture configuration matching Table II of the manuscript."""

    n_species: int = NUM_SPECIES
    n_forcing: int = NUM_FORCING
    n_canopy_extra: int = 2  # LAI, phenology
    d_local: int = 128
    d_landscape: int = 96
    n_local_blocks: int = 4
    n_landscape_blocks: int = 4
    local_modes: int = 24
    landscape_modes: int = 16
    n_regimes: int = 5
    koopman_dim: int = 64
    hydro_heads: int = 4
    flow_width: int = 192
    flow_samples_train: int = 2
    flow_samples_test: int = 32
    flow_ode_steps: int = 10
    isotope_adapter_rank: int = 8
    projection_tol: float = 1e-7
    coord_fourier_freqs: int = 6
    n_sources: int = 6
    dropout: float = 0.05

    # Ablation switches (Table VI)
    use_regime_morphing: bool = True
    use_koopman: bool = True
    use_directional_attention: bool = True
    use_species_switching: bool = True
    use_flow_matching: bool = True
    use_isotope_sharing: bool = True
    use_volatilization_gateway: bool = True
    use_conservative_projection: bool = True

    def as_ablation(self, name: str) -> "IodoMORPHConfig":
        """Return a copy configured for one of the 8 Table VI ablation variants."""
        cfg = IodoMORPHConfig(**asdict(self))
        mapping = {
            "full": {},
            "fixed_operator": {"use_regime_morphing": False},
            "no_koopman": {"use_koopman": False},
            "no_directional_attention": {"use_directional_attention": False},
            "no_species_switching": {"use_species_switching": False},
            "deterministic_assimilation": {"use_flow_matching": False},
            "no_isotope_sharing": {"use_isotope_sharing": False},
            "no_volatilization_gateway": {"use_volatilization_gateway": False},
            "no_conservative_projection": {"use_conservative_projection": False},
        }
        if name not in mapping:
            raise ValueError(f"Unknown ablation '{name}'. Expected one of {sorted(mapping)}")
        for k, v in mapping[name].items():
            setattr(cfg, k, v)
        return cfg

    @classmethod
    def compact(cls) -> "IodoMORPHConfig":
        """Compact configuration for fast CPU unit tests and demos."""
        return cls(
            d_local=32,
            d_landscape=24,
            n_local_blocks=2,
            n_landscape_blocks=2,
            local_modes=6,
            landscape_modes=4,
            n_regimes=5,
            koopman_dim=16,
            hydro_heads=2,
            flow_width=48,
            flow_samples_train=2,
            flow_samples_test=8,
            flow_ode_steps=4,
            isotope_adapter_rank=4,
            coord_fourier_freqs=4,
        )


@dataclass
class LossWeights:
    """Loss weights for Eq. (20)."""

    obs: float = 1.0
    fm: float = 1.0
    op: float = 1.0
    spec: float = 0.5
    cons: float = 2.0
    iso: float = 0.25
    reg: float = 0.05
    koopman: float = 0.10
    cal: float = 0.10
    diag_dom: float = 0.05


@dataclass
class TrainConfig:
    """Optimization and numerical settings (Sec. IV.C, Table II)."""

    lr: float = 3e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-4
    pretrain_epochs: int = 100
    warmup_epochs: int = 10
    max_epochs: int = 300
    patience: int = 30
    grad_clip_norm: float = 1.0
    use_amp: bool = True
    primary_seeds: tuple[int, ...] = (13, 29, 47, 71, 101)
    loss_weights: LossWeights = field(default_factory=LossWeights)
    koopman_stability_eps: float = 1e-4
    router_tv_weight: float = 0.1
    device: str = "cpu"


@dataclass
class EvalConfig:
    """Evaluation and statistical testing settings (Sec. IV.D-E)."""

    n_spatial_folds: int = 5
    buffer_cells: int = 2
    bootstrap_replicates: int = 10000
    confidence_level: float = 0.95
    block_length: int = 4


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load YAML configuration file."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
