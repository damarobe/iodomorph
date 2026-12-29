"""Loaders for the real evidence tiers described in Section V & Table III.

Each loader attaches the exact EvidenceTier and source metadata, retains below-detection
values as left-censored records (never replacing with half-DL), and preserves publication,
site, or soil grouping keys for leakage-controlled evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..constants import EvidenceTier, ObservationSource
from .schema import ObservationRecord


def load_ukts_geotiff(
    iodine_tif: str | Path,
    se_tif: str | Path | None = None,
    forest_mask_tif: str | Path | None = None,
) -> dict[str, Any]:
    """Load UK Compiled Topsoil (UKTS) 500-m GeoTIFF iodine grid (bgsukts2024).

    Requires optional ``rasterio`` package. Returns raw gridded observations,
    predicted standard error (if provided), forest mask, and georeferencing metadata.
    """
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError(
            "Loading UKTS GeoTIFF rasters requires 'rasterio'. "
            "Install with: pip install 'iodomorph[geo]'"
        ) from exc

    with rasterio.open(iodine_tif) as src:
        iodine = src.read(1).astype(np.float32)
        nodata = src.nodata
        transform = src.transform
        crs = str(src.crs)

    valid = np.isfinite(iodine)
    if nodata is not None:
        valid &= iodine != nodata
    valid &= iodine >= 0.0

    se = None
    if se_tif is not None:
        with rasterio.open(se_tif) as src_se:
            se = src_se.read(1).astype(np.float32)

    forest_mask = valid.copy()
    if forest_mask_tif is not None:
        with rasterio.open(forest_mask_tif) as src_fm:
            fm = src_fm.read(1)
            forest_mask = valid & (fm > 0)

    return {
        "iodine_mg_kg": iodine,
        "se_mg_kg": se,
        "valid_mask": valid,
        "forest_mask": forest_mask,
        "transform": transform,
        "crs": crs,
        "evidence_tier": EvidenceTier.OPEN_GRIDDED_OBSERVATION,
        "source": ObservationSource.UKTS,
    }


def _parse_censored_value(val: Any) -> tuple[float, bool, float]:
    """Parse numeric or '<DL' string into (value, is_censored, detection_limit)."""
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("<"):
            dl = float(s[1:].strip())
            return dl, True, dl
        return float(s), False, 0.0
    v = float(val)
    return v, False, 0.0


def load_bgs_literature_csv(
    csv_path: str | Path,
    collapse_site_duplicates: bool = True,
) -> list[ObservationRecord]:
    """Load BGS CR/03/004N literature soil iodine database (Johnson 2003).

    Groups records by publication/reference and optionally collapses exact site
    duplicates to prevent cross-split leakage (Table III).
    """
    df = pd.read_csv(csv_path)
    if collapse_site_duplicates:
        dedup_cols = [c for c in ("publication", "site", "lat", "lon", "depth_cm") if c in df.columns]
        if dedup_cols:
            df = df.drop_duplicates(subset=dedup_cols, keep="first")

    records: list[ObservationRecord] = []
    for _, row in df.iterrows():
        raw_i = row.get("iodine_mg_kg", row.get("iodine", np.nan))
        if pd.isna(raw_i):
            continue
        val, is_cens, dl = _parse_censored_value(raw_i)
        x = float(row.get("lon", row.get("x", 0.0)))
        y = float(row.get("lat", row.get("y", 0.0)))
        z = float(row.get("depth_m", float(row.get("depth_cm", 15.0)) / 100.0))
        pub = str(row.get("publication", row.get("source_ref", "unknown_pub")))
        records.append(
            ObservationRecord(
                r=(x, y),
                z=z,
                t=float(row.get("year", 2000.0)) * 365.25,
                y=np.array([val], dtype=np.float32),
                mask=np.array([1.0], dtype=np.float32),
                quality=np.array([float(row.get("quality", 1.0))], dtype=np.float32),
                source=ObservationSource.BGS,
                evidence_tier=EvidenceTier.OPEN_LITERATURE_DATABASE,
                is_censored=np.array([is_cens], dtype=bool),
                detection_limit=np.array([dl], dtype=np.float32),
                group_id=pub,
                is_digitized=bool(row.get("is_digitized", False)),
                metadata={k: row[k] for k in df.columns if k not in ("iodine_mg_kg", "iodine")},
            )
        )
    return records


def load_french_profiles_csv(
    csv_path: str | Path,
    exclude_unverified_digitized: bool = True,
) -> list[ObservationRecord]:
    """Load French forest iodine profile benchmark (Roulier et al. 2019).

    Retains reported horizon depth support [z_top, z_bot] and site grouping for
    complete site holdout (no within-site depth leakage).
    """
    df = pd.read_csv(csv_path)
    records: list[ObservationRecord] = []
    for _, row in df.iterrows():
        is_dig = bool(row.get("is_digitized", False))
        is_verified = bool(row.get("digitized_verified", not is_dig))
        if exclude_unverified_digitized and is_dig and not is_verified:
            continue
        val, is_cens, dl = _parse_censored_value(row["iodine_mg_kg"])
        z_top = float(row.get("z_top_m", 0.0))
        z_bot = float(row.get("z_bot_m", 0.1))
        site = str(row.get("site", "unknown_site"))
        records.append(
            ObservationRecord(
                r=(float(row.get("lon", 0.0)), float(row.get("lat", 0.0))),
                z=0.5 * (z_top + z_bot),
                t=float(row.get("t_days", 0.0)),
                y=np.array([val], dtype=np.float32),
                mask=np.array([1.0], dtype=np.float32),
                quality=np.array([float(row.get("se_mg_kg", 0.1))], dtype=np.float32),
                source=ObservationSource.FOREST_PROFILE,
                evidence_tier=EvidenceTier.PUBLISHED_FIELD_BENCHMARK,
                is_censored=np.array([is_cens], dtype=bool),
                detection_limit=np.array([dl], dtype=np.float32),
                z_interval=(z_top, z_bot),
                group_id=site,
                is_digitized=is_dig,
            )
        )
    return records


def load_incubation_csv(csv_path: str | Path) -> list[ObservationRecord]:
    """Load controlled soil incubation kinetics (Shetaya et al. 2012).

    Preserves soil_id grouping so full time courses stay together in leave-one-soil-out CV.
    """
    df = pd.read_csv(csv_path)
    records: list[ObservationRecord] = []
    for _, row in df.iterrows():
        vals = np.array(
            [
                float(row.get("I_minus_frac", np.nan)),
                float(row.get("IO3_minus_frac", np.nan)),
                float(row.get("org_frac", np.nan)),
            ],
            dtype=np.float32,
        )
        mask = np.isfinite(vals).astype(np.float32)
        vals = np.nan_to_num(vals, nan=0.0)
        records.append(
            ObservationRecord(
                r=(0.0, 0.0),
                z=0.05,
                t=float(row.get("t_days", 0.0)),
                y=vals,
                mask=mask,
                quality=np.array([float(row.get("temp_C", 20.0))], dtype=np.float32),
                source=ObservationSource.INCUBATION,
                evidence_tier=EvidenceTier.PUBLISHED_CONTROLLED_BENCHMARK,
                group_id=str(row.get("soil_id", "soil_0")),
                is_digitized=bool(row.get("is_digitized", False)),
            )
        )
    return records


def load_thiry_scenarios_csv(csv_path: str | Path) -> list[ObservationRecord]:
    """Load published 127I/129I forest scenario envelopes (Thiry et al. 2022)."""
    df = pd.read_csv(csv_path)
    records: list[ObservationRecord] = []
    for _, row in df.iterrows():
        vals = np.array(
            [
                float(row.get("stock_127", np.nan)),
                float(row.get("stock_129", np.nan)),
                float(row.get("ratio_129_127", np.nan)),
            ],
            dtype=np.float32,
        )
        mask = np.isfinite(vals).astype(np.float32)
        vals = np.nan_to_num(vals, nan=0.0)
        records.append(
            ObservationRecord(
                r=(0.0, 0.0),
                z=0.0,
                t=float(row.get("year", 0.0)) * 365.25,
                y=vals,
                mask=mask,
                quality=np.array([1.0], dtype=np.float32),
                source=ObservationSource.ISOTOPE_SCENARIO,
                evidence_tier=EvidenceTier.PUBLISHED_MODEL_BENCHMARK,
                group_id=str(row.get("scenario", "baseline")),
                is_digitized=bool(row.get("is_digitized", False)),
            )
        )
    return records
