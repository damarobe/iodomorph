"""Data harmonization, leakage-controlled splits, loaders, and synthetic suite."""

from .loaders import (
    load_bgs_literature_csv,
    load_french_profiles_csv,
    load_incubation_csv,
    load_thiry_scenarios_csv,
    load_ukts_geotiff,
)
from .sampler import SourceBalancedBatch, SourceBalancedDataLoader
from .schema import FieldSample, ObservationRecord, PointObservationBatch
from .splits import (
    SpatialBlockSplit,
    TrainOnlyScaler,
    coast_to_interior_split,
    group_kfold_split,
    leave_one_group_out_splits,
    spatial_block_kfold_splits,
)
from .synthetic import (
    SyntheticBenchmarkSuite,
    build_synthetic_suite,
    generate_dual_isotope_trajectory,
    generate_incubation_series,
    generate_long_horizon_trajectory,
    generate_synthetic_ecosystem_field,
)

__all__ = [
    "FieldSample",
    "ObservationRecord",
    "PointObservationBatch",
    "SpatialBlockSplit",
    "TrainOnlyScaler",
    "spatial_block_kfold_splits",
    "coast_to_interior_split",
    "group_kfold_split",
    "leave_one_group_out_splits",
    "load_ukts_geotiff",
    "load_bgs_literature_csv",
    "load_french_profiles_csv",
    "load_incubation_csv",
    "load_thiry_scenarios_csv",
    "SourceBalancedBatch",
    "SourceBalancedDataLoader",
    "SyntheticBenchmarkSuite",
    "build_synthetic_suite",
    "generate_synthetic_ecosystem_field",
    "generate_incubation_series",
    "generate_long_horizon_trajectory",
    "generate_dual_isotope_trajectory",
]
