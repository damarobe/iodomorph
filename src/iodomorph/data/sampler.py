"""Source-balanced multi-dataset sampler (Sec. IV.C & Table II).

Each training step composes:
    1 spatial raster tile + 1 literature/site group + 1 process-series group (when available).
Missing modalities are simply None (no zero-valued pseudo-labels are introduced).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .schema import FieldSample


@dataclass
class SourceBalancedBatch:
    """One balanced multi-source optimization step."""

    raster: FieldSample | None = None
    site: FieldSample | None = None
    process: FieldSample | None = None

    def available_samples(self) -> list[FieldSample]:
        return [s for s in (self.raster, self.site, self.process) if s is not None]


class SourceBalancedDataLoader:
    """Prevents dense raster datasets from overwhelming smaller site/process datasets."""

    def __init__(
        self,
        rasters: list[FieldSample],
        sites: list[FieldSample] | None = None,
        processes: list[FieldSample] | None = None,
        steps_per_epoch: int | None = None,
        seed: int = 13,
    ) -> None:
        self.rasters = list(rasters)
        self.sites = list(sites) if sites else []
        self.processes = list(processes) if processes else []
        self.steps_per_epoch = steps_per_epoch or max(
            1, len(self.rasters), len(self.sites), len(self.processes)
        )
        self.seed = seed
        self._epoch = 0

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self) -> Iterator[SourceBalancedBatch]:
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1

        r_idx = rng.permutation(len(self.rasters)) if self.rasters else []
        s_idx = rng.permutation(len(self.sites)) if self.sites else []
        p_idx = rng.permutation(len(self.processes)) if self.processes else []

        for step in range(self.steps_per_epoch):
            raster = self.rasters[int(r_idx[step % len(self.rasters)])] if self.rasters else None
            site = self.sites[int(s_idx[step % len(self.sites)])] if self.sites else None
            proc = self.processes[int(p_idx[step % len(self.processes)])] if self.processes else None
            yield SourceBalancedBatch(raster=raster, site=site, process=proc)
