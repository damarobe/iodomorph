"""Unified baseline factory for all Table I methods."""

from __future__ import annotations

from typing import Any

from .mechanistic import MechanisticFVBaseline
from .operators import DeepONetBaseline, FNOBaseline, KNOBaseline, KoopmanAEBaseline, PINOBaseline
from .sequence_models import GRUDBaseline, NeuralCDEBaseline, TransformerBaseline
from .tabular_xgb import XGBoostIodineBaseline

BASELINE_NAMES: tuple[str, ...] = (
    "xgboost",
    "gru_d",
    "transformer",
    "neural_cde",
    "fno",
    "deeponet",
    "koopman_ae",
    "kno",
    "pino",
    "mechanistic_fv",
)


def build_baseline(name: str, compact: bool = False, **kwargs: Any):
    """Instantiate any of the 10 Table I baselines (full Table I widths or compact CPU widths)."""
    key = name.lower().replace("-", "_").replace(" ", "_")
    w = 32 if compact else 128
    k_dim = 16 if compact else 64
    modes = 6 if compact else 20
    n_blk = 2 if compact else 4

    if key == "xgboost":
        return XGBoostIodineBaseline(
            n_estimators=50 if compact else 1000,
            max_depth=4 if compact else 6,
            learning_rate=0.05 if compact else 0.03,
            **kwargs,
        )
    if key == "gru_d":
        return GRUDBaseline(hidden_dim=w, dropout=0.10, **kwargs)
    if key == "transformer":
        return TransformerBaseline(d_model=w, n_heads=4 if compact else 8, n_layers=n_blk, **kwargs)
    if key == "neural_cde":
        return NeuralCDEBaseline(hidden_dim=w, **kwargs)
    if key == "fno":
        return FNOBaseline(width=w, n_blocks=n_blk, n_modes=modes, **kwargs)
    if key == "deeponet":
        return DeepONetBaseline(width=w, n_layers=n_blk, **kwargs)
    if key == "koopman_ae":
        return KoopmanAEBaseline(latent_dim=k_dim, **kwargs)
    if key == "kno":
        return KNOBaseline(width=w, n_blocks=n_blk, n_modes=min(modes, 16), **kwargs)
    if key == "pino":
        return PINOBaseline(width=w, n_blocks=n_blk, n_modes=modes, **kwargs)
    if key == "mechanistic_fv":
        return MechanisticFVBaseline(**kwargs)
    raise ValueError(f"Unknown baseline '{name}'. Expected one of {BASELINE_NAMES}")
