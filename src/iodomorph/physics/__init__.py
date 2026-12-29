"""Physics components: differentiable conservative projection and 3D FV simulator."""

from .projection import (
    ConservativeProjection,
    compute_inventory,
    compute_mce,
    compute_pci,
    water_filling_projection,
)
from .simulator import (
    FVSimulationResult,
    MechanisticFVParams,
    MechanisticFVSimulator,
    coarsen_field_conservative,
    refine_field_conservative,
)

__all__ = [
    "ConservativeProjection",
    "compute_inventory",
    "compute_mce",
    "compute_pci",
    "water_filling_projection",
    "FVSimulationResult",
    "MechanisticFVParams",
    "MechanisticFVSimulator",
    "coarsen_field_conservative",
    "refine_field_conservative",
]
