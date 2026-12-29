"""Baseline models from Table I."""

from .factory import BASELINE_NAMES, build_baseline
from .mechanistic import MechanisticFVBaseline
from .operators import DeepONetBaseline, FNOBaseline, KNOBaseline, KoopmanAEBaseline, PINOBaseline
from .sequence_models import GRUDBaseline, NeuralCDEBaseline, TransformerBaseline
from .tabular_xgb import XGBoostIodineBaseline

__all__ = [
    "BASELINE_NAMES",
    "build_baseline",
    "XGBoostIodineBaseline",
    "GRUDBaseline",
    "TransformerBaseline",
    "NeuralCDEBaseline",
    "FNOBaseline",
    "DeepONetBaseline",
    "KoopmanAEBaseline",
    "KNOBaseline",
    "PINOBaseline",
    "MechanisticFVBaseline",
]
