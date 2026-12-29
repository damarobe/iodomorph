"""Transparent explicitly-synthetic pretraining and stress-testing suite (Sec. V.D).

Every sample produced here is tagged ``EvidenceTier.EXPLICITLY_SYNTHETIC`` so synthetic
trajectories are never confused with empirical field measurements.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..constants import (
    DEFAULT_NATURAL_ISOTOPE_RATIO,
    FORCING_INDEX,
    NUM_FORCING,
    NUM_SPECIES,
    EvidenceTier,
    ObservationSource,
)
from ..physics.simulator import MechanisticFVParams, MechanisticFVSimulator
from .schema import FieldSample


def _smooth_spatial_noise(
    rng: np.random.Generator,
    height: int,
    width: int,
    correlation_passes: int = 3,
) -> np.ndarray:
    """Generate smooth 2D Gaussian field via repeated separable smoothing."""
    arr = rng.normal(0.0, 1.0, size=(height, width)).astype(np.float32)
    for _ in range(correlation_passes):
        padded = np.pad(arr, 1, mode="edge")
        arr = (
            4.0 * padded[1:-1, 1:-1]
            + padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
        ) / 8.0
    std = float(arr.std())
    return (arr - float(arr.mean())) / (std if std > 1e-6 else 1.0)


def generate_synthetic_ecosystem_field(
    rng: np.random.Generator,
    nz: int = 4,
    height: int = 16,
    width: int = 16,
    dt_days: float = 30.0,
    regime: str = "standard",
    source: ObservationSource = ObservationSource.SYNTHETIC,
    group_id: str = "syn_0",
    obs_fraction: float = 0.6,
    include_species_obs: bool = True,
    include_dual_isotope: bool = False,
    zero_net_forcing: bool = False,
    wet_pulse_factor: float = 1.0,
) -> FieldSample:
    """Generate one synthetic 3D space-depth-time forest iodine transition using FV physics."""
    # Depth strata: z=0 canopy (0.0 m), z=1 organic humus (0.05 m), z>=2 mineral soil
    dz_arr = np.array([0.05] + [0.05 * (2.0 ** i) for i in range(max(0, nz - 1))], dtype=np.float32)[:nz]
    z_coords = np.cumsum(dz_arr) - 0.5 * dz_arr
    # Cell volume: horizontal area (1.0 normalized unit) * dz
    volumes = torch.from_numpy(dz_arr).view(1, nz, 1, 1).expand(1, nz, height, width).clone()

    # Spatial gradients: coast on left (x = 0) -> interior on right (x = 1)
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    s_soc = _smooth_spatial_noise(rng, height, width)
    s_ph = _smooth_spatial_noise(rng, height, width)
    s_eh = _smooth_spatial_noise(rng, height, width)
    s_elev = _smooth_spatial_noise(rng, height, width, correlation_passes=4) + 0.6 * xx

    # Topographic gradients (dx, dy)
    gy, gx = np.gradient(s_elev)
    topo_grad = torch.from_numpy(np.stack([gx, gy], axis=0).astype(np.float32))

    # Regime-specific environmental baselines
    ph_base = 5.2
    soc_base = 4.5
    eh_base = 300.0
    q_base = 2.0
    t_base = 11.0
    if regime == "ood_organic":
        soc_base = 12.0
        ph_base = 4.4
    elif regime == "ood_acidic":
        ph_base = 3.5
        soc_base = 5.5
    elif regime == "ood_reducing":
        eh_base = 40.0
    elif regime == "ood_flushed":
        q_base = 6.5

    forcing_np = np.zeros((NUM_FORCING, nz, height, width), dtype=np.float32)
    depth_decay = np.exp(-2.5 * z_coords)[:, None, None]  # organic matter concentrated near surface

    T_2d = t_base + 3.0 * (1.0 - yy) + 1.5 * _smooth_spatial_noise(rng, height, width)
    theta_2d = np.clip(0.32 + 0.08 * _smooth_spatial_noise(rng, height, width) - 0.05 * s_elev, 0.12, 0.78)
    pH_2d = np.clip(ph_base + 0.7 * s_ph, 3.0, 8.2)
    Eh_2d = np.clip(eh_base + 90.0 * s_eh - 180.0 * (theta_2d - 0.35), -150.0, 550.0)
    SOC_2d = np.clip(soc_base * np.exp(0.45 * s_soc), 0.3, 35.0)
    DOC_2d = np.clip(12.0 + 2.5 * SOC_2d + 3.0 * _smooth_spatial_noise(rng, height, width), 1.0, 120.0)
    Fe_2d = np.clip(18.0 + 7.0 * _smooth_spatial_noise(rng, height, width), 2.0, 60.0)
    Al_2d = np.clip(22.0 + 8.0 * _smooth_spatial_noise(rng, height, width), 2.0, 70.0)
    P_2d = np.clip((2.5 + 1.8 * np.exp(-2.0 * xx) + 0.6 * _smooth_spatial_noise(rng, height, width)) * wet_pulse_factor, 0.1, 30.0)
    Q_2d = np.clip((q_base * (0.5 + 0.4 * P_2d / 2.5)), 0.05, 25.0)
    D_wet_2d = np.clip(0.0015 * np.exp(-1.8 * xx) * (P_2d / 2.5) + 0.0003, 1e-4, 0.015)
    D_dry_2d = np.clip(0.0008 * np.exp(-1.5 * xx) + 0.00015, 5e-5, 0.008)
    VPD_2d = np.clip(0.75 + 0.25 * (T_2d - 10.0) / 10.0 + 0.1 * _smooth_spatial_noise(rng, height, width), 0.1, 2.5)

    if zero_net_forcing:
        D_wet_2d[:] = 0.0
        D_dry_2d[:] = 0.0

    forcing_np[FORCING_INDEX["T"]] = T_2d[None] - 1.5 * z_coords[:, None, None]
    forcing_np[FORCING_INDEX["theta_w"]] = np.clip(theta_2d[None] + 0.12 * z_coords[:, None, None], 0.1, 0.88)
    forcing_np[FORCING_INDEX["pH"]] = np.clip(pH_2d[None] + 0.6 * z_coords[:, None, None], 3.0, 8.5)
    forcing_np[FORCING_INDEX["Eh"]] = Eh_2d[None] - 140.0 * z_coords[:, None, None]
    forcing_np[FORCING_INDEX["SOC"]] = SOC_2d[None] * depth_decay
    forcing_np[FORCING_INDEX["DOC"]] = DOC_2d[None] * (0.3 + 0.7 * depth_decay)
    forcing_np[FORCING_INDEX["Fe"]] = Fe_2d[None] * (0.7 + 0.8 * z_coords[:, None, None])
    forcing_np[FORCING_INDEX["Al"]] = Al_2d[None] * (0.7 + 0.8 * z_coords[:, None, None])
    forcing_np[FORCING_INDEX["P"]] = P_2d[None]
    forcing_np[FORCING_INDEX["Q"]] = Q_2d[None] * (1.0 - 0.35 * z_coords[:, None, None]).clip(0.2, 1.5)
    forcing_np[FORCING_INDEX["D_wet"]] = D_wet_2d[None]
    forcing_np[FORCING_INDEX["D_dry"]] = D_dry_2d[None]
    forcing_np[FORCING_INDEX["VPD"]] = VPD_2d[None]

    canopy_extra = torch.from_numpy(
        np.stack(
            [
                np.clip(4.5 + 1.2 * _smooth_spatial_noise(rng, height, width), 0.5, 9.0),
                np.clip(0.65 + 0.2 * _smooth_spatial_noise(rng, height, width), 0.1, 1.0),
            ],
            axis=0,
        ).astype(np.float32)
    )

    # Initial iodine state (mg/kg equivalent): soil holds ~99.9% vs canopy,
    # enriched in coastal + organic-rich + oxide-rich soils
    total_i_2d = np.clip(
        2.5
        + 4.5 * np.exp(-1.8 * xx)
        + 0.45 * SOC_2d
        + 0.08 * (Fe_2d + Al_2d)
        + 0.8 * _smooth_spatial_noise(rng, height, width),
        0.3,
        40.0,
    ).astype(np.float32)

    state_np = np.zeros((NUM_SPECIES, nz, height, width), dtype=np.float32)
    # Canopy stratum (z=0) holds a very small fraction (~0.5%) compared to soil horizons
    z_profile_weights = np.array([0.02] + [1.2 * np.exp(-1.8 * z) for z in z_coords[1:]], dtype=np.float32)[:nz]
    z_profile_weights = z_profile_weights / (z_profile_weights.mean() + 1e-8)

    total_3d = total_i_2d[None, :, :] * z_profile_weights[:, None, None]
    # Speciation split depends on Eh, pH, SOC
    oxic = 1.0 / (1.0 + np.exp(-(forcing_np[FORCING_INDEX["Eh"]] - 200.0) / 80.0))
    org_share = np.clip(0.35 + 0.04 * forcing_np[FORCING_INDEX["SOC"]], 0.25, 0.82)
    inorg_share = 1.0 - org_share - 0.03
    state_np[0] = total_3d * inorg_share * (1.0 - 0.65 * oxic)      # I-
    state_np[1] = total_3d * inorg_share * (0.65 * oxic)            # IO3-
    state_np[2] = total_3d * org_share * 0.35                       # orgL
    state_np[3] = total_3d * org_share * 0.65                       # orgS
    state_np[4] = total_3d * 0.03                                   # vol

    state_t = torch.from_numpy(state_np).clamp_min(1e-5)
    forcing = torch.from_numpy(forcing_np)

    params = MechanisticFVParams.sample_random(rng, regime=regime)
    sim = MechanisticFVSimulator(params=params)
    res = sim.step(
        state=state_t.unsqueeze(0),
        forcing=forcing.unsqueeze(0),
        volumes=volumes.unsqueeze(0),
        dt_days=dt_days,
        isotope=127,
        topo_grad=topo_grad.unsqueeze(0),
        canopy_extra=canopy_extra.unsqueeze(0),
        zero_net_forcing=zero_net_forcing,
    )
    state_next = res.state.squeeze(0)

    # Compute true topsoil total-I and species fractions
    top_idx = 1 if nz > 1 else 0
    total_i_target = state_next[:, top_idx].sum(dim=0)  # (H, W)
    total_i_mask = torch.from_numpy((rng.random((height, width)) < obs_fraction).astype(np.float32))
    # Simulate ~5% left-censored BDL values at low concentrations
    dl_thresh = float(torch.quantile(total_i_target, 0.05).item())
    total_i_censored = (total_i_target <= dl_thresh).to(torch.float32) * total_i_mask

    species_denom = state_next.sum(dim=0, keepdim=True).clamp_min(1e-8)
    species_target = state_next / species_denom
    if include_species_obs:
        species_mask = torch.from_numpy((rng.random((1, nz, height, width)) < obs_fraction).astype(np.float32))
    else:
        species_mask = torch.zeros((1, nz, height, width), dtype=torch.float32)

    obs_info_field = total_i_mask.view(1, 1, height, width).expand(1, nz, height, width).clone()
    forcing_mask = torch.ones_like(forcing)

    # Dual isotope (129I)
    state_t_129 = None
    state_next_129 = None
    ext_src_129 = None
    iso_ratio_target = None
    if include_dual_isotope:
        # Scale 129I in units of 1e-9 relative to 127I (anthropogenic nuclear-reprocessing pulse)
        pulse_factor = float(rng.uniform(0.5, 5.0))
        state_t_129 = state_t * (1e-8 * pulse_factor)
        ext_src_129 = torch.zeros_like(state_t)
        # Coastal/atmospheric 129I pulse entering surface layers
        ext_src_129[0, 0] = 2e-9 * pulse_factor * torch.from_numpy(np.exp(-1.2 * xx))
        ext_src_129[1, 0] = 1e-9 * pulse_factor * torch.from_numpy(np.exp(-1.2 * xx))
        res_129 = sim.step(
            state=state_t_129.unsqueeze(0),
            forcing=forcing.unsqueeze(0),
            volumes=volumes.unsqueeze(0),
            dt_days=dt_days,
            isotope=129,
            external_source=ext_src_129.unsqueeze(0),
            topo_grad=topo_grad.unsqueeze(0),
            canopy_extra=canopy_extra.unsqueeze(0),
            zero_net_forcing=zero_net_forcing,
        )
        state_next_129 = res_129.state.squeeze(0)
        b127 = float((state_next * volumes).sum().item())
        b129 = float((state_next_129 * volumes).sum().item())
        iso_ratio_target = b129 / (b127 + 1e-12)

    # Slow storage characteristic time scale (days) implied by params.k_min_stable
    true_tau_days = 1.0 / max(params.k_min_stable, 1e-8)

    return FieldSample(
        state_t=state_t,
        forcing=forcing,
        volumes=volumes,
        dt_days=dt_days,
        evidence_tier=EvidenceTier.EXPLICITLY_SYNTHETIC,
        source=source,
        state_next=state_next,
        total_i_target=total_i_target,
        total_i_mask=total_i_mask,
        total_i_censored=total_i_censored,
        species_target=species_target,
        species_mask=species_mask,
        forcing_mask=forcing_mask,
        obs_info_field=obs_info_field,
        topo_grad=topo_grad,
        canopy_extra=canopy_extra,
        z_coords=torch.from_numpy(z_coords),
        dz=torch.from_numpy(dz_arr),
        deposition_target=float(res.deposition.item()),
        weathering_target=float(res.weathering.item()),
        leaching_target=float(res.leaching.item()),
        volatilization_target=float(res.volatilization.item()),
        lateral_export_target=float(res.lateral_export.item()),
        state_t_129=state_t_129,
        state_next_129=state_next_129,
        external_source_129=ext_src_129,
        isotope_ratio_target=iso_ratio_target,
        group_id=group_id,
        regime_tag=regime,
        true_tau_days=true_tau_days,
    )


def generate_incubation_series(
    rng: np.random.Generator,
    n_soils: int = 9,
    temperatures_c: tuple[float, ...] = (10.0, 20.0),
    time_points_days: tuple[float, ...] = (1.0, 3.0, 7.0, 14.0, 30.0, 60.0),
) -> list[FieldSample]:
    """Generate explicitly-synthetic incubation kinetics mirroring Shetaya et al. (2012)."""
    samples: list[FieldSample] = []
    regimes = ["standard", "standard", "ood_organic", "ood_acidic", "ood_reducing",
               "standard", "ood_organic", "ood_acidic", "standard"]
    for s_idx in range(n_soils):
        reg = regimes[s_idx % len(regimes)]
        params = MechanisticFVParams.sample_random(rng, regime=reg)
        sim = MechanisticFVSimulator(params=params)
        for temp in temperatures_c:
            base = generate_synthetic_ecosystem_field(
                rng, nz=2, height=4, width=4, dt_days=1.0, regime=reg,
                source=ObservationSource.INCUBATION, group_id=f"syn_soil_{s_idx}",
                obs_fraction=1.0, include_species_obs=True, zero_net_forcing=True,
            )
            base.forcing[FORCING_INDEX["T"]] = float(temp)
            base.forcing[FORCING_INDEX["Q"]] = 0.0
            # Spike iodide / iodate at t=0
            x_cur = base.state_t.clone()
            x_cur[0] += 2.0
            x_cur[1] += 1.5
            prev_t = 0.0
            for t_day in time_points_days:
                dt = t_day - prev_t
                res = sim.step(
                    state=x_cur.unsqueeze(0),
                    forcing=base.forcing.unsqueeze(0),
                    volumes=base.volumes.unsqueeze(0),
                    dt_days=dt,
                    isotope=129,
                    zero_net_forcing=True,
                )
                x_next = res.state.squeeze(0)
                sp_target = x_next / x_next.sum(dim=0, keepdim=True).clamp_min(1e-8)
                samples.append(
                    FieldSample(
                        state_t=x_cur.clone(),
                        forcing=base.forcing.clone(),
                        volumes=base.volumes.clone(),
                        dt_days=dt,
                        evidence_tier=EvidenceTier.EXPLICITLY_SYNTHETIC,
                        source=ObservationSource.INCUBATION,
                        state_next=x_next.clone(),
                        total_i_target=x_next[:, 0].sum(dim=0),
                        total_i_mask=torch.ones((4, 4), dtype=torch.float32),
                        species_target=sp_target,
                        species_mask=torch.ones((1, 2, 4, 4), dtype=torch.float32),
                        forcing_mask=torch.ones_like(base.forcing),
                        obs_info_field=torch.ones((1, 2, 4, 4), dtype=torch.float32),
                        topo_grad=base.topo_grad.clone(),
                        canopy_extra=base.canopy_extra.clone(),
                        z_coords=base.z_coords.clone(),
                        dz=base.dz.clone(),
                        t_days=prev_t,
                        deposition_target=0.0,
                        weathering_target=0.0,
                        leaching_target=0.0,
                        volatilization_target=0.0,
                        lateral_export_target=0.0,
                        group_id=f"syn_soil_{s_idx}",
                        regime_tag=reg,
                        true_tau_days=1.0 / max(params.k_min_stable, 1e-8),
                    )
                )
                x_cur = x_next
                prev_t = t_day
    return samples


def generate_long_horizon_trajectory(
    rng: np.random.Generator,
    horizons_years: tuple[float, ...] = (1.0, 10.0, 100.0),
    nz: int = 4,
    height: int = 8,
    width: int = 8,
    zero_net_forcing: bool = False,
) -> list[FieldSample]:
    """Generate long-horizon (1-y, 10-y, 100-y) synthetic trajectories for T4."""
    traj: list[FieldSample] = []
    base = generate_synthetic_ecosystem_field(
        rng, nz=nz, height=height, width=width, dt_days=365.25,
        source=ObservationSource.SYNTHETIC, group_id="syn_long",
        include_dual_isotope=True, zero_net_forcing=zero_net_forcing,
    )
    params = MechanisticFVParams.sample_random(rng)
    sim = MechanisticFVSimulator(params=params)
    true_tau_days = 1.0 / max(params.k_min_stable, 1e-8)

    for h_yr in horizons_years:
        dt_days = h_yr * 365.25
        res127 = sim.step(
            state=base.state_t.unsqueeze(0),
            forcing=base.forcing.unsqueeze(0),
            volumes=base.volumes.unsqueeze(0),
            dt_days=dt_days,
            isotope=127,
            topo_grad=base.topo_grad.unsqueeze(0),
            canopy_extra=base.canopy_extra.unsqueeze(0),
            zero_net_forcing=zero_net_forcing,
        )
        res129 = sim.step(
            state=base.state_t_129.unsqueeze(0),
            forcing=base.forcing.unsqueeze(0),
            volumes=base.volumes.unsqueeze(0),
            dt_days=dt_days,
            isotope=129,
            external_source=base.external_source_129.unsqueeze(0) if not zero_net_forcing else None,
            topo_grad=base.topo_grad.unsqueeze(0),
            canopy_extra=base.canopy_extra.unsqueeze(0),
            zero_net_forcing=zero_net_forcing,
        )
        sn127 = res127.state.squeeze(0)
        sn129 = res129.state.squeeze(0)
        b127 = float((sn127 * base.volumes).sum().item())
        b129 = float((sn129 * base.volumes).sum().item())
        traj.append(
            FieldSample(
                state_t=base.state_t.clone(),
                forcing=base.forcing.clone(),
                volumes=base.volumes.clone(),
                dt_days=dt_days,
                evidence_tier=EvidenceTier.EXPLICITLY_SYNTHETIC,
                source=ObservationSource.ISOTOPE_SCENARIO,
                state_next=sn127,
                total_i_target=sn127[:, 1 if nz > 1 else 0].sum(dim=0),
                total_i_mask=torch.ones((height, width), dtype=torch.float32),
                species_target=sn127 / sn127.sum(dim=0, keepdim=True).clamp_min(1e-8),
                species_mask=torch.ones((1, nz, height, width), dtype=torch.float32),
                forcing_mask=torch.ones_like(base.forcing),
                obs_info_field=torch.ones((1, nz, height, width), dtype=torch.float32),
                topo_grad=base.topo_grad.clone(),
                canopy_extra=base.canopy_extra.clone(),
                z_coords=base.z_coords.clone(),
                dz=base.dz.clone(),
                deposition_target=float(res127.deposition.item()),
                weathering_target=float(res127.weathering.item()),
                leaching_target=float(res127.leaching.item()),
                volatilization_target=float(res127.volatilization.item()),
                lateral_export_target=float(res127.lateral_export.item()),
                state_t_129=base.state_t_129.clone(),
                state_next_129=sn129,
                external_source_129=base.external_source_129.clone() if not zero_net_forcing else torch.zeros_like(base.state_t_129),
                isotope_ratio_target=b129 / (b127 + 1e-12),
                group_id=f"syn_long_{int(h_yr)}y",
                true_tau_days=true_tau_days,
            )
        )
    return traj


def generate_dual_isotope_trajectory(
    rng: np.random.Generator,
    deposition_multiplier: float = 1.0,
    nz: int = 4,
    height: int = 8,
    width: int = 8,
    dt_days: float = 365.25,
) -> FieldSample:
    """Generate dual-isotope perturbation sample for T5 direction-consistency testing."""
    sample = generate_synthetic_ecosystem_field(
        rng, nz=nz, height=height, width=width, dt_days=dt_days,
        source=ObservationSource.ISOTOPE_SCENARIO, group_id="syn_iso",
        include_dual_isotope=True,
    )
    if deposition_multiplier != 1.0 and sample.external_source_129 is not None:
        sample.external_source_129 = sample.external_source_129 * deposition_multiplier
        sim = MechanisticFVSimulator()
        res_129 = sim.step(
            state=sample.state_t_129.unsqueeze(0),
            forcing=sample.forcing.unsqueeze(0),
            volumes=sample.volumes.unsqueeze(0),
            dt_days=dt_days,
            isotope=129,
            external_source=sample.external_source_129.unsqueeze(0),
            topo_grad=sample.topo_grad.unsqueeze(0),
            canopy_extra=sample.canopy_extra.unsqueeze(0),
        )
        sample.state_next_129 = res_129.state.squeeze(0)
        b127 = float((sample.state_next * sample.volumes).sum().item())
        b129 = float((sample.state_next_129 * sample.volumes).sum().item())
        sample.isotope_ratio_target = b129 / (b127 + 1e-12)
    return sample


@dataclass
class SyntheticBenchmarkSuite:
    """Explicitly-synthetic dataset suite organized into the study's T1-T5 tasks."""

    train_rasters: list[FieldSample]
    val_rasters: list[FieldSample]
    test_rasters: list[FieldSample]
    site_records: list[FieldSample]
    process_profiles: list[FieldSample]
    incubations: list[FieldSample]
    ood_organic: list[FieldSample]
    ood_acidic: list[FieldSample]
    long_horizon: list[FieldSample]
    zero_forcing_drift: list[FieldSample]
    dual_isotope_base: list[FieldSample]
    dual_isotope_high: list[FieldSample]
    wet_pulse_series: list[FieldSample]


def build_synthetic_suite(
    seed: int = 13,
    nz: int = 4,
    height: int = 12,
    width: int = 12,
    n_train: int = 12,
    n_val: int = 4,
    n_test: int = 4,
) -> SyntheticBenchmarkSuite:
    """Build a complete, seed-deterministic explicitly-synthetic suite for T1-T5."""
    rng = np.random.default_rng(seed)
    dts = [7.0, 30.0, 90.0, 365.25]

    train_rasters = [
        generate_synthetic_ecosystem_field(
            rng, nz=nz, height=height, width=width, dt_days=dts[i % len(dts)],
            source=ObservationSource.UKTS, group_id=f"train_block_{i}",
            include_dual_isotope=(i % 2 == 0),
        )
        for i in range(n_train)
    ]
    val_rasters = [
        generate_synthetic_ecosystem_field(
            rng, nz=nz, height=height, width=width, dt_days=30.0,
            source=ObservationSource.UKTS, group_id=f"val_block_{i}",
            include_dual_isotope=True,
        )
        for i in range(n_val)
    ]
    test_rasters = [
        generate_synthetic_ecosystem_field(
            rng, nz=nz, height=height, width=width, dt_days=30.0,
            source=ObservationSource.UKTS, group_id=f"test_block_{i}",
            include_dual_isotope=True,
        )
        for i in range(n_test)
    ]
    site_records = [
        generate_synthetic_ecosystem_field(
            rng, nz=nz, height=height, width=width, dt_days=30.0,
            source=ObservationSource.BGS, group_id=f"pub_{i % 5}",
            obs_fraction=0.25, include_species_obs=False,
        )
        for i in range(max(5, n_train // 2))
    ]
    process_profiles = [
        generate_synthetic_ecosystem_field(
            rng, nz=nz, height=height, width=width, dt_days=30.0,
            source=ObservationSource.FOREST_PROFILE, group_id=f"site_{i}",
            obs_fraction=0.5, include_species_obs=True,
        )
        for i in range(max(4, n_val))
    ]
    incubations = generate_incubation_series(rng, n_soils=5, temperatures_c=(10.0, 20.0), time_points_days=(1.0, 7.0, 30.0))
    ood_organic = [
        generate_synthetic_ecosystem_field(
            rng, nz=nz, height=height, width=width, dt_days=30.0, regime="ood_organic",
            group_id=f"ood_org_{i}",
        )
        for i in range(max(2, n_test // 2))
    ]
    ood_acidic = [
        generate_synthetic_ecosystem_field(
            rng, nz=nz, height=height, width=width, dt_days=30.0, regime="ood_acidic",
            group_id=f"ood_acid_{i}",
        )
        for i in range(max(2, n_test // 2))
    ]
    long_horizon = generate_long_horizon_trajectory(rng, horizons_years=(1.0, 10.0, 100.0), nz=nz, height=height, width=width)
    zero_forcing_drift = generate_long_horizon_trajectory(
        rng, horizons_years=(10.0, 100.0), nz=nz, height=height, width=width, zero_net_forcing=True
    )
    dual_iso_base = [generate_dual_isotope_trajectory(rng, deposition_multiplier=1.0, nz=nz, height=height, width=width) for _ in range(3)]
    dual_iso_high = [generate_dual_isotope_trajectory(rng, deposition_multiplier=3.0, nz=nz, height=height, width=width) for _ in range(3)]
    wet_pulse_series = [
        generate_synthetic_ecosystem_field(
            rng, nz=nz, height=height, width=width, dt_days=float(d),
            wet_pulse_factor=3.5 if d <= 7 else 1.0, group_id=f"wet_pulse_{d}",
        )
        for d in (1, 3, 7, 14, 30)
    ]

    return SyntheticBenchmarkSuite(
        train_rasters=train_rasters,
        val_rasters=val_rasters,
        test_rasters=test_rasters,
        site_records=site_records,
        process_profiles=process_profiles,
        incubations=incubations,
        ood_organic=ood_organic,
        ood_acidic=ood_acidic,
        long_horizon=long_horizon,
        zero_forcing_drift=zero_forcing_drift,
        dual_isotope_base=dual_iso_base,
        dual_isotope_high=dual_iso_high,
        wet_pulse_series=wet_pulse_series,
    )
