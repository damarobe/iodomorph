"""IodoMORPH: Regime-Adaptive Neural Operator Digital Twin for Forest Iodine Cycling."""

from .config import EvalConfig, IodoMORPHConfig, LossWeights, TrainConfig
from .constants import (
    FORCING_NAMES,
    LAMBDA_129_PER_DAY,
    LAMBDA_129_PER_YEAR,
    REGIME_LABELS,
    SPECIES_NAMES,
    EvidenceTier,
    ObservationSource,
)
from .models.iodomorph import IodoMORPH, IodoMORPHOutput
from .physics.projection import ConservativeProjection, compute_inventory, compute_mce, compute_pci
from .physics.simulator import MechanisticFVParams, MechanisticFVSimulator

__all__ = [
    "IodoMORPH",
    "IodoMORPHOutput",
    "IodoMORPHConfig",
    "LossWeights",
    "TrainConfig",
    "EvalConfig",
    "SPECIES_NAMES",
    "FORCING_NAMES",
    "REGIME_LABELS",
    "LAMBDA_129_PER_DAY",
    "LAMBDA_129_PER_YEAR",
    "EvidenceTier",
    "ObservationSource",
    "ConservativeProjection",
    "compute_inventory",
    "compute_mce",
    "compute_pci",
    "MechanisticFVParams",
    "MechanisticFVSimulator",
]
