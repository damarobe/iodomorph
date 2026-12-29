"""Physical constants, variable schemas, and enumerations for IodoMORPH."""

from __future__ import annotations

import math
from enum import Enum

# Eq. (1): 5-component continuous iodine state vector X(r, z, t) in R_+^5
SPECIES_NAMES: tuple[str, ...] = (
    "I_minus",     # Mobile iodide (I-)
    "IO3_minus",   # Iodate (IO3-)
    "orgL",        # Labile organically bound iodine
    "orgS",        # Stabilized organically bound iodine
    "vol",         # Volatile-precursor iodine pool
)
NUM_SPECIES: int = len(SPECIES_NAMES)

# Indices for convenience
IDX_I_MINUS: int = 0
IDX_IO3_MINUS: int = 1
IDX_ORG_L: int = 2
IDX_ORG_S: int = 3
IDX_VOL: int = 4

# Eq. (2): 13-component environmental forcing vector u
FORCING_NAMES: tuple[str, ...] = (
    "T",        # Temperature (deg C)
    "theta_w",  # Volumetric soil water content (m3/m3)
    "pH",       # Soil pH
    "Eh",       # Redox potential (mV)
    "SOC",      # Soil organic carbon (% or g/kg)
    "DOC",      # Dissolved organic carbon (mg/L)
    "Fe",       # Extractable/oxide Fe content (g/kg)
    "Al",       # Extractable/oxide Al content (g/kg)
    "P",        # Precipitation (mm/day)
    "Q",        # Hydrological water flux (mm/day)
    "D_wet",    # Wet atmospheric iodine deposition (ug/m2/day)
    "D_dry",    # Dry atmospheric iodine deposition (ug/m2/day)
    "VPD",      # Vapor pressure deficit (kPa)
)
NUM_FORCING: int = len(FORCING_NAMES)
FORCING_INDEX: dict[str, int] = {name: i for i, name in enumerate(FORCING_NAMES)}

# Regime interpretive labels (Sec. III.B, K = 5 primary regimes)
REGIME_LABELS: tuple[str, ...] = (
    "oxic-mineral",
    "reducing-mobile",
    "organic-retentive",
    "hydrologically-flushed",
    "volatilization-active",
)

# Radioactive decay of I-129 (Sec. I & Eq. 6): half-life ~ 1.57e7 years
I129_HALF_LIFE_YEARS: float = 1.57e7
I129_HALF_LIFE_DAYS: float = I129_HALF_LIFE_YEARS * 365.25
LAMBDA_129_PER_YEAR: float = math.log(2.0) / I129_HALF_LIFE_YEARS
LAMBDA_129_PER_DAY: float = math.log(2.0) / I129_HALF_LIFE_DAYS

# Natural background atomic ratio 129I / 127I ~ 1e-12; anthropogenically elevated up to ~1e-6
DEFAULT_NATURAL_ISOTOPE_RATIO: float = 1.0e-12


class EvidenceTier(str, Enum):
    """Evidence tiers defined in Table III (Section V.A)."""

    OPEN_GRIDDED_OBSERVATION = "open_gridded_observation"       # UKTS 500-m raster
    OPEN_LITERATURE_DATABASE = "open_literature_database"       # BGS CR/03/004N
    PUBLISHED_FIELD_BENCHMARK = "published_field_benchmark"     # French forest profiles (Roulier 2019)
    PUBLISHED_CONTROLLED_BENCHMARK = "published_controlled_benchmark"  # Soil incubation (Shetaya 2012)
    EXPLICITLY_SYNTHETIC = "explicitly_synthetic"               # Mechanistic FV trajectory suite
    PUBLISHED_MODEL_BENCHMARK = "published_model_benchmark"     # 127I/129I forest scenarios (Thiry 2022)


class ObservationSource(str, Enum):
    """Observation modality/source identifiers d_n."""

    UKTS = "ukts"
    BGS = "bgs"
    FOREST_PROFILE = "forest_profile"
    INCUBATION = "incubation"
    SYNTHETIC = "synthetic"
    ISOTOPE_SCENARIO = "isotope_scenario"
