"""3D Finite-Volume reaction-transport iodine simulator (Sec. V.D & Mechanistic FV baseline).

Evolves five non-negative iodine pools:
    [I-, IO3-, orgL, orgS, vol]
across canopy/soil depth strata z and horizontal grid (H, W) with exact finite-volume
mass conservation (PCI = 0.00), dual-isotope (127I / 129I) tracking with analytical
129I decay, and literature-bounded biogeochemical parameter ranges.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..constants import (
    FORCING_INDEX,
    IDX_I_MINUS,
    IDX_IO3_MINUS,
    IDX_ORG_L,
    IDX_ORG_S,
    IDX_VOL,
    LAMBDA_129_PER_DAY,
    NUM_SPECIES,
)


@dataclass
class MechanisticFVParams:
    """Literature-bounded process rate parameters (day^-1 or dimensionless).

    Ranges reflect Whitehead (1973), Shetaya et al. (2012), Roulier et al. (2018, 2019),
    Kaplan et al. (2014), and Thiry et al. (2022).
    """

    # Speciation kinetics (day^-1 at reference T = 15 degC)
    k_ox_base: float = 0.035          # I- -> IO3- oxidation under oxic conditions
    k_red_base: float = 0.080         # IO3- -> I- reduction under reducing/organic conditions
    k_iodination_base: float = 0.045  # I- -> orgL organification driven by SOC/DOC
    k_io3_org_base: float = 0.015     # IO3- -> orgL via reactive intermediates
    k_stab_base: float = 0.0012       # orgL -> orgS stabilization (multi-year)
    k_min_labile: float = 0.0040      # orgL -> I- mineralization
    k_min_stable: float = 2.5e-5      # orgS -> orgL slow century-scale renewal (Thiry 2022)
    k_vol_prod: float = 0.0025        # I-/orgL -> vol precursor formation

    # Sorption retardation sensitivity
    kd_fe_al: float = 1.8             # Oxide sorption strength (stronger at low pH)
    kd_soc: float = 1.2               # Organic matter sorption strength
    ph_ref: float = 5.5

    # Transport parameters
    diff_z: float = 0.008             # Vertical dispersion (m^2 / day equivalent)
    adv_z_scale: float = 0.025        # Downward infiltration coupling with Q
    lat_scale: float = 0.012          # Lateral subsurface flow coupling
    root_uptake_rate: float = 0.0008  # Minor root uptake (Roulier 2018)
    litterfall_rate: float = 0.003    # Canopy-to-forest-floor recycling

    # Volatilization and boundary parameters
    k_soil_vol: float = 0.006         # Soil surface vol -> atmosphere
    k_can_vol: float = 0.004          # Canopy vol -> atmosphere
    dep_iodide_frac: float = 0.55     # Wet/dry deposition split between I- and IO3-
    dep_canopy_capture: float = 0.35  # Fraction intercepted by canopy vs throughfall
    weathering_rate: float = 1.0e-5   # Minor mineral weathering input (ug/m3/day)

    @classmethod
    def sample_random(
        cls,
        rng: np.random.Generator,
        regime: str = "standard",
    ) -> "MechanisticFVParams":
        """Sample literature-consistent parameter set, optionally for OOD regimes."""
        u = lambda lo, hi: float(rng.uniform(lo, hi))
        lu = lambda lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        params = cls(
            k_ox_base=lu(0.01, 0.09),
            k_red_base=lu(0.02, 0.18),
            k_iodination_base=lu(0.015, 0.12),
            k_io3_org_base=lu(0.005, 0.04),
            k_stab_base=lu(4e-4, 4e-3),
            k_min_labile=lu(1e-3, 1.2e-2),
            k_min_stable=lu(8e-6, 8e-5),
            k_vol_prod=lu(5e-4, 8e-3),
            kd_fe_al=u(0.8, 3.2),
            kd_soc=u(0.6, 2.5),
            diff_z=lu(0.002, 0.02),
            adv_z_scale=lu(0.008, 0.06),
            lat_scale=lu(0.004, 0.03),
            k_soil_vol=lu(0.001, 0.02),
            k_can_vol=lu(0.001, 0.015),
        )
        if regime == "ood_organic":
            params.k_iodination_base *= 2.2
            params.kd_soc *= 2.0
            params.k_stab_base *= 1.8
        elif regime == "ood_acidic":
            params.kd_fe_al *= 2.2
            params.k_ox_base *= 0.5
            params.k_iodination_base *= 1.5
        elif regime == "ood_reducing":
            params.k_red_base *= 2.8
            params.k_ox_base *= 0.25
        elif regime == "ood_flushed":
            params.adv_z_scale *= 2.5
            params.lat_scale *= 2.5
        return params


@dataclass
class FVSimulationResult:
    """Output of a single or multi-step finite-volume step."""

    state: torch.Tensor            # (B, 5, Nz, H, W)
    deposition: torch.Tensor       # (B,) total deposition mass added
    weathering: torch.Tensor       # (B,) total weathering mass added
    leaching: torch.Tensor         # (B,) total drainage/leaching mass removed
    volatilization: torch.Tensor   # (B,) total volatilization mass removed
    lateral_export: torch.Tensor   # (B,) total lateral export mass removed
    decay_loss: torch.Tensor       # (B,) radioactive decay loss (0 for I-127)
    soil_vol_map: torch.Tensor     # (B, H, W)
    canopy_vol_map: torch.Tensor   # (B, H, W)


class MechanisticFVSimulator:
    """Mass-conserving finite-volume solver for forest iodine cycling.

    Uses operator splitting (sub-stepped explicit conservative fluxes + positivity-
    preserving reaction kinetics) so that:
        1. X >= 0 everywhere by construction.
        2. Eq. (5) inventory balance holds to machine precision (PCI = 0.00).
    """

    def __init__(
        self,
        params: MechanisticFVParams | None = None,
        n_substeps_per_day: int = 2,
    ) -> None:
        self.params = params or MechanisticFVParams()
        self.n_substeps_per_day = max(1, n_substeps_per_day)

    def _reaction_step(
        self,
        x: torch.Tensor,
        forcing: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        """Cell-wise mass-conserving speciation transition using matrix-free splitting."""
        p = self.params
        T = forcing[:, FORCING_INDEX["T"]]
        theta_w = forcing[:, FORCING_INDEX["theta_w"]].clamp(0.05, 0.95)
        pH = forcing[:, FORCING_INDEX["pH"]].clamp(2.5, 9.0)
        Eh = forcing[:, FORCING_INDEX["Eh"]]  # mV, typically -200 to +600
        SOC = forcing[:, FORCING_INDEX["SOC"]].clamp_min(0.0)
        DOC = forcing[:, FORCING_INDEX["DOC"]].clamp_min(0.0)

        # Arrhenius-like Q10 temperature factor around 15 C
        q10 = torch.pow(2.0, ((T - 15.0) / 10.0).clamp(-3.0, 3.0))
        oxic_gate = torch.sigmoid((Eh - 200.0) / 80.0)
        acid_gate = torch.sigmoid((p.ph_ref - pH) * 1.2)
        org_factor = (0.2 + 0.15 * SOC + 0.02 * DOC).clamp(0.1, 8.0)

        k_ox = p.k_ox_base * q10 * oxic_gate
        k_red = p.k_red_base * q10 * (1.0 - oxic_gate) * (0.5 + 0.1 * SOC).clamp(0.3, 4.0)
        k_iod = p.k_iodination_base * q10 * org_factor * (0.6 + 0.8 * acid_gate)
        k_io3_org = p.k_io3_org_base * q10 * org_factor
        k_stab = p.k_stab_base * q10 * (0.5 + 0.12 * SOC).clamp(0.3, 4.0)
        k_min_l = p.k_min_labile * q10 * (0.4 + theta_w)
        k_min_s = p.k_min_stable * q10
        k_vol_p = p.k_vol_prod * q10 * (0.3 + 0.1 * SOC + 0.02 * DOC).clamp(0.2, 5.0) * theta_w

        # Build exact conservative generator M (columns sum to 0) per cell and apply
        # first-order positivity-preserving explicit/implicit update:
        # Use exponential-like exact rate cap per substep: outflow fraction = 1 - exp(-out_rate * dt)
        x_im = x[:, IDX_I_MINUS]
        x_io3 = x[:, IDX_IO3_MINUS]
        x_ol = x[:, IDX_ORG_L]
        x_os = x[:, IDX_ORG_S]
        x_vol = x[:, IDX_VOL]

        # Outflows from each pool (bounded by 1 - exp(-sum_rates * dt) => guaranteed X >= 0)
        r_im_tot = (k_ox + k_iod + 0.5 * k_vol_p).clamp_min(1e-12)
        f_im = -torch.expm1(-r_im_tot * dt)
        im_to_io3 = x_im * f_im * (k_ox / r_im_tot)
        im_to_ol = x_im * f_im * (k_iod / r_im_tot)
        im_to_vol = x_im * f_im * (0.5 * k_vol_p / r_im_tot)

        r_io3_tot = (k_red + k_io3_org).clamp_min(1e-12)
        f_io3 = -torch.expm1(-r_io3_tot * dt)
        io3_to_im = x_io3 * f_io3 * (k_red / r_io3_tot)
        io3_to_ol = x_io3 * f_io3 * (k_io3_org / r_io3_tot)

        r_ol_tot = (k_stab + k_min_l + 0.5 * k_vol_p).clamp_min(1e-12)
        f_ol = -torch.expm1(-r_ol_tot * dt)
        ol_to_os = x_ol * f_ol * (k_stab / r_ol_tot)
        ol_to_im = x_ol * f_ol * (k_min_l / r_ol_tot)
        ol_to_vol = x_ol * f_ol * (0.5 * k_vol_p / r_ol_tot)

        f_os = -torch.expm1(-k_min_s * dt)
        os_to_ol = x_os * f_os

        # Minor condensation / re-sorption of volatile precursor back to I-
        k_vol_back = 0.005 * (1.0 - theta_w).clamp(0.1, 0.9)
        f_vol = -torch.expm1(-k_vol_back * dt)
        vol_to_im = x_vol * f_vol

        new_im = x_im - (im_to_io3 + im_to_ol + im_to_vol) + io3_to_im + ol_to_im + vol_to_im
        new_io3 = x_io3 - (io3_to_im + io3_to_ol) + im_to_io3
        new_ol = x_ol - (ol_to_os + ol_to_im + ol_to_vol) + im_to_ol + io3_to_ol + os_to_ol
        new_os = x_os - os_to_ol + ol_to_os
        new_vol = x_vol - vol_to_im + im_to_vol + ol_to_vol

        return torch.stack([new_im, new_io3, new_ol, new_os, new_vol], dim=1).clamp_min(0.0)

    def _mobility_factor(self, forcing: torch.Tensor) -> torch.Tensor:
        """Species-dependent aqueous mobility (1 / retardation factor) shape (B, 5, Nz, H, W)."""
        p = self.params
        pH = forcing[:, FORCING_INDEX["pH"]].clamp(2.5, 9.0)
        SOC = forcing[:, FORCING_INDEX["SOC"]].clamp_min(0.0)
        Fe = forcing[:, FORCING_INDEX["Fe"]].clamp_min(0.0)
        Al = forcing[:, FORCING_INDEX["Al"]].clamp_min(0.0)

        acid = torch.sigmoid((p.ph_ref - pH) * 1.1)
        oxide = 0.05 * (Fe + Al)
        # I- is more mobile than IO3- (which sorbs strongly on Fe/Al oxides); orgS is essentially immobile
        rd_im = 1.0 + 0.35 * p.kd_fe_al * acid * oxide + 0.25 * p.kd_soc * 0.1 * SOC
        rd_io3 = 1.0 + 1.50 * p.kd_fe_al * (0.4 + acid) * oxide + 0.30 * p.kd_soc * 0.1 * SOC
        rd_ol = 1.0 + 2.50 * p.kd_soc * (0.2 + 0.15 * SOC)
        rd_os = torch.full_like(rd_im, 200.0)
        rd_vol = torch.full_like(rd_im, 2.0)

        return torch.stack([1.0 / rd_im, 1.0 / rd_io3, 1.0 / rd_ol, 1.0 / rd_os, 1.0 / rd_vol], dim=1)

    def step(
        self,
        state: torch.Tensor,
        forcing: torch.Tensor,
        volumes: torch.Tensor,
        dt_days: float,
        isotope: int = 127,
        external_source: torch.Tensor | None = None,
        topo_grad: torch.Tensor | None = None,
        canopy_extra: torch.Tensor | None = None,
        zero_net_forcing: bool = False,
    ) -> FVSimulationResult:
        """Advance state by dt_days using exact finite-volume conservation.

        Args:
            state: Current iodine field (B, 5, Nz, H, W) >= 0.
            forcing: Environmental forcing (B, 13, Nz, H, W).
            volumes: Cell volumes (B, 1, Nz, H, W) or (1, 1, Nz, H, W).
            dt_days: Forecast interval in days.
            isotope: 127 or 129.
            external_source: Optional extra source rate (B, 5, Nz, H, W) in mass/vol/day.
            topo_grad: Optional (B, 2, H, W) lateral hydraulic/topographic gradient (gx, gy).
            canopy_extra: Optional (B, 2, H, W) containing (LAI, phenology).
            zero_net_forcing: If True, zeroes deposition, weathering, leaching, volatilization,
                and lateral export (for zero-net-input drift tests).
        """
        device = state.device
        x = state.to(torch.float64).clamp_min(0.0)
        u = forcing.to(torch.float64)
        vol = torch.broadcast_to(volumes.to(torch.float64), (x.shape[0], 1, *x.shape[2:]))
        bsz, _, nz, height, width = x.shape

        # Adaptive substepping for long horizons (e.g., 10-y or 100-y) while keeping stability
        if dt_days <= 30.0:
            n_steps = max(1, int(round(dt_days * self.n_substeps_per_day)))
        elif dt_days <= 365.25:
            n_steps = max(12, int(round(dt_days / 7.0)))
        else:
            n_steps = max(24, min(240, int(round(dt_days / 30.0))))
        dt = float(dt_days) / n_steps

        total_dep = torch.zeros(bsz, dtype=torch.float64, device=device)
        total_weath = torch.zeros(bsz, dtype=torch.float64, device=device)
        total_leach = torch.zeros(bsz, dtype=torch.float64, device=device)
        total_volat = torch.zeros(bsz, dtype=torch.float64, device=device)
        total_lat = torch.zeros(bsz, dtype=torch.float64, device=device)
        soil_vol_acc = torch.zeros((bsz, height, width), dtype=torch.float64, device=device)
        can_vol_acc = torch.zeros((bsz, height, width), dtype=torch.float64, device=device)

        p = self.params
        Q = u[:, FORCING_INDEX["Q"]].clamp_min(0.0)           # (B, Nz, H, W)
        T = u[:, FORCING_INDEX["T"]]
        theta_w = u[:, FORCING_INDEX["theta_w"]].clamp(0.05, 0.95)
        VPD = u[:, FORCING_INDEX["VPD"]].clamp_min(0.0)
        D_wet = u[:, FORCING_INDEX["D_wet"], 0].clamp_min(0.0)  # (B, H, W)
        D_dry = u[:, FORCING_INDEX["D_dry"], 0].clamp_min(0.0)  # (B, H, W)

        if canopy_extra is not None:
            lai = canopy_extra[:, 0].to(torch.float64).clamp_min(0.1)
            phen = canopy_extra[:, 1].to(torch.float64).clamp(0.0, 1.0)
        else:
            lai = torch.full((bsz, height, width), 4.0, dtype=torch.float64, device=device)
            phen = torch.full((bsz, height, width), 0.7, dtype=torch.float64, device=device)

        if topo_grad is not None:
            gx = topo_grad[:, 0].to(torch.float64)  # (B, H, W)
            gy = topo_grad[:, 1].to(torch.float64)
        else:
            gx = torch.zeros((bsz, height, width), dtype=torch.float64, device=device)
            gy = torch.zeros((bsz, height, width), dtype=torch.float64, device=device)

        mob = self._mobility_factor(u)  # (B, 5, Nz, H, W)
        # Convert concentrations to cell masses M = X * V for exact FV bookkeeping
        mass = x * vol  # (B, 5, Nz, H, W)

        for _ in range(n_steps):
            # 1. Local speciation reaction (exact mass conservation per cell)
            conc = mass / vol.clamp_min(1e-12)
            conc = self._reaction_step(conc, u, dt)
            mass = conc * vol

            # 2. Internal vertical advection + dispersion (unconditionally positive & exact mass conservation)
            if nz > 1:
                # Downward infiltration flux across interior faces z -> z+1
                q_face = p.adv_z_scale * 0.5 * (Q[:, :-1] + Q[:, 1:])  # (B, Nz-1, H, W)
                rate_down = (q_face.unsqueeze(1) * mob[:, :, :-1]).clamp_min(0.0)
                frac_down = (-torch.expm1(-rate_down * dt)).clamp(0.0, 0.40)
                flux_down = mass[:, :, :-1] * frac_down

                # Vertical diffusive exchange (symmetric conservative, total outflow <= 0.4 + 0.2 + 0.2 = 0.8)
                d_rate = (p.diff_z * 0.5 * (mob[:, :, :-1] + mob[:, :, 1:])).clamp_min(0.0)
                frac_diff = (-torch.expm1(-d_rate * dt)).clamp(0.0, 0.20)
                c_up = mass[:, :, :-1] / vol[:, :, :-1].clamp_min(1e-12)
                c_dn = mass[:, :, 1:] / vol[:, :, 1:].clamp_min(1e-12)
                v_harm = 2.0 * vol[:, :, :-1] * vol[:, :, 1:] / (vol[:, :, :-1] + vol[:, :, 1:]).clamp_min(1e-12)
                flux_diff = (c_up - c_dn) * v_harm * frac_diff
                flux_diff = torch.clamp(flux_diff, min=-0.20 * mass[:, :, 1:], max=0.20 * mass[:, :, :-1])

                net_z = flux_down + flux_diff
                delta_m = torch.zeros_like(mass)
                delta_m[:, :, :-1] -= net_z
                delta_m[:, :, 1:] += net_z
                mass = mass + delta_m

                # Sequential canopy (z=0) <-> floor (z=1) litterfall & root uptake (exact conservation)
                f_lit = (-torch.expm1(torch.tensor(-p.litterfall_rate * dt, dtype=torch.float64, device=device))).clamp(0.0, 0.9)
                lit_flux = mass[:, IDX_ORG_L : IDX_ORG_L + 1, 0:1] * f_lit
                f_root = (-torch.expm1(torch.tensor(-p.root_uptake_rate * dt, dtype=torch.float64, device=device))).clamp(0.0, 0.9)
                root_flux = mass[:, IDX_I_MINUS : IDX_I_MINUS + 1, 1:2] * f_root

                delta_bio = torch.zeros_like(mass)
                delta_bio[:, IDX_ORG_L : IDX_ORG_L + 1, 0:1] -= lit_flux
                delta_bio[:, IDX_ORG_L : IDX_ORG_L + 1, 1:2] += lit_flux
                delta_bio[:, IDX_I_MINUS : IDX_I_MINUS + 1, 1:2] -= root_flux
                delta_bio[:, IDX_I_MINUS : IDX_I_MINUS + 1, 0:1] += root_flux
                mass = mass + delta_bio

            # 3. Internal horizontal lateral transport (conservative upwind + dispersion)
            if height > 1:
                vy = p.lat_scale * (0.1 + Q[:, :, :-1, :]) * gy[:, None, :-1, :]
                pos_y = vy.clamp_min(0.0).unsqueeze(1) * mob[:, :, :, :-1, :]
                neg_y = (-vy).clamp_min(0.0).unsqueeze(1) * mob[:, :, :, 1:, :]
                f_py = (-torch.expm1(-pos_y * dt)).clamp(0.0, 0.25)
                f_ny = (-torch.expm1(-neg_y * dt)).clamp(0.0, 0.25)
                flux_y = mass[:, :, :, :-1, :] * f_py - mass[:, :, :, 1:, :] * f_ny
                dm_y = torch.zeros_like(mass)
                dm_y[:, :, :, :-1, :] -= flux_y
                dm_y[:, :, :, 1:, :] += flux_y
                mass = (mass + dm_y).clamp_min(0.0)

            if width > 1:
                vx = p.lat_scale * (0.1 + Q[:, :, :, :-1]) * gx[:, None, :, :-1]
                pos_x = vx.clamp_min(0.0).unsqueeze(1) * mob[:, :, :, :, :-1]
                neg_x = (-vx).clamp_min(0.0).unsqueeze(1) * mob[:, :, :, :, 1:]
                f_px = (-torch.expm1(-pos_x * dt)).clamp(0.0, 0.25)
                f_nx = (-torch.expm1(-neg_x * dt)).clamp(0.0, 0.25)
                flux_x = mass[:, :, :, :, :-1] * f_px - mass[:, :, :, :, 1:] * f_nx
                dm_x = torch.zeros_like(mass)
                dm_x[:, :, :, :, :-1] -= flux_x
                dm_x[:, :, :, :, 1:] += flux_x
                mass = (mass + dm_x).clamp_min(0.0)

            # 4. External boundary fluxes (unless zero_net_forcing is True)
            if not zero_net_forcing:
                # 4a. Atmospheric deposition: background (D_wet + D_dry) applies to 127I;
                # trace 129I receives its own isotope-specific external_source deposition history.
                z_soil = 1 if nz > 1 else 0
                step_dep = torch.zeros(bsz, dtype=torch.float64, device=device)
                if isotope == 127:
                    dep_total_rate = D_wet + D_dry  # (B, H, W)
                    dep_mass_cell = dep_total_rate * dt
                    can_share = p.dep_canopy_capture if nz > 1 else 0.0
                    soil_share = 1.0 - can_share

                    dep_im_can = dep_mass_cell * can_share * p.dep_iodide_frac
                    dep_io3_can = dep_mass_cell * can_share * (1.0 - p.dep_iodide_frac)
                    dep_im_soil = dep_mass_cell * soil_share * p.dep_iodide_frac
                    dep_io3_soil = dep_mass_cell * soil_share * (1.0 - p.dep_iodide_frac)

                    if nz > 1:
                        mass[:, IDX_I_MINUS, 0] += dep_im_can
                        mass[:, IDX_IO3_MINUS, 0] += dep_io3_can
                    mass[:, IDX_I_MINUS, z_soil] += dep_im_soil
                    mass[:, IDX_IO3_MINUS, z_soil] += dep_io3_soil
                    step_dep = step_dep + dep_mass_cell.reshape(bsz, -1).sum(dim=-1)

                if external_source is not None:
                    ext_m = external_source.to(torch.float64).clamp_min(0.0) * vol * dt
                    mass = mass + ext_m
                    step_dep = step_dep + ext_m.reshape(bsz, -1).sum(dim=-1)
                total_dep = total_dep + step_dep

                # 4b. Minor mineral weathering input into deepest mineral layer (stable 127I only)
                if isotope == 127:
                    weath_m = p.weathering_rate * vol[:, 0, -1] * dt
                    mass[:, IDX_I_MINUS, -1] += weath_m
                    total_weath = total_weath + weath_m.reshape(bsz, -1).sum(dim=-1)

                # 4c. Deep drainage / leaching out of bottom boundary (z = Nz - 1)
                q_bot = p.adv_z_scale * Q[:, -1]  # (B, H, W)
                r_leach = (q_bot.unsqueeze(1) * mob[:, :, -1]).clamp_min(0.0)
                f_leach = (-torch.expm1(-r_leach * dt)).clamp(0.0, 0.5)
                leach_m = mass[:, :, -1] * f_leach
                mass[:, :, -1] -= leach_m
                total_leach = total_leach + leach_m.reshape(bsz, -1).sum(dim=-1)

                # 4d. Volatilization from soil surface and canopy to atmosphere
                temp_f = torch.pow(1.8, ((T[:, z_soil] - 15.0) / 10.0).clamp(-3.0, 3.0))
                r_svol = p.k_soil_vol * temp_f * (0.4 + theta_w[:, z_soil])
                f_svol = (-torch.expm1(-r_svol * dt)).clamp(0.0, 0.5)
                svol_m = mass[:, IDX_VOL, z_soil] * f_svol
                mass[:, IDX_VOL, z_soil] -= svol_m
                soil_vol_acc = soil_vol_acc + svol_m

                if nz > 1:
                    r_cvol = p.k_can_vol * temp_f * (0.3 + 0.2 * VPD[:, 0]) * (0.2 + 0.15 * lai * phen)
                    f_cvol = (-torch.expm1(-r_cvol * dt)).clamp(0.0, 0.5)
                    cvol_m = mass[:, IDX_VOL, 0] * f_cvol
                    mass[:, IDX_VOL, 0] -= cvol_m
                    can_vol_acc = can_vol_acc + cvol_m
                else:
                    cvol_m = torch.zeros_like(svol_m)

                total_volat = total_volat + (svol_m + cvol_m).reshape(bsz, -1).sum(dim=-1)

                # 4e. Lateral export out of downstream domain perimeter
                r_lat_out = p.lat_scale * 0.25 * Q.clamp_min(0.0).unsqueeze(1) * mob
                f_lat = (-torch.expm1(-r_lat_out * dt)).clamp(0.0, 0.2)
                edge_mask = torch.zeros((1, 1, 1, height, width), dtype=torch.float64, device=device)
                edge_mask[:, :, :, -1, :] = 1.0
                edge_mask[:, :, :, :, -1] = 1.0
                lat_m = mass * f_lat * edge_mask
                mass = mass - lat_m
                total_lat = total_lat + lat_m.reshape(bsz, -1).sum(dim=-1)

        # 5. Analytical radioactive decay for 129I (Eq. 6 & Eq. 22)
        if isotope == 129:
            decay_frac = -torch.expm1(torch.tensor(-LAMBDA_129_PER_DAY * dt_days, dtype=torch.float64, device=device))
            b_before_decay = mass.reshape(bsz, -1).sum(dim=-1)
            decay_loss = b_before_decay * decay_frac
            mass = mass * (1.0 - decay_frac)
        else:
            decay_loss = torch.zeros(bsz, dtype=torch.float64, device=device)

        x_next = (mass / vol.clamp_min(1e-12)).clamp_min(0.0)
        return FVSimulationResult(
            state=x_next.to(state.dtype),
            deposition=total_dep.to(torch.float32),
            weathering=total_weath.to(torch.float32),
            leaching=total_leach.to(torch.float32),
            volatilization=total_volat.to(torch.float32),
            lateral_export=total_lat.to(torch.float32),
            decay_loss=decay_loss.to(torch.float32),
            soil_vol_map=soil_vol_acc.to(torch.float32),
            canopy_vol_map=can_vol_acc.to(torch.float32),
        )


def coarsen_field_conservative(
    state: torch.Tensor,
    volumes: torch.Tensor,
    factor: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Volume-conservative horizontal coarsening (for resolution-transfer tests)."""
    bsz, n_ch, nz, height, width = state.shape
    h_new = height // factor
    w_new = width // factor
    h_trim = h_new * factor
    w_trim = w_new * factor

    v = torch.broadcast_to(volumes, (bsz, 1, nz, height, width))[:, :, :, :h_trim, :w_trim]
    x = state[:, :, :, :h_trim, :w_trim]
    mass = x * v

    mass_c = mass.reshape(bsz, n_ch, nz, h_new, factor, w_new, factor).sum(dim=(4, 6))
    vol_c = v.reshape(bsz, 1, nz, h_new, factor, w_new, factor).sum(dim=(4, 6))
    x_c = mass_c / vol_c.clamp_min(1e-12)
    return x_c, vol_c


def refine_field_conservative(
    state: torch.Tensor,
    volumes: torch.Tensor,
    factor: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Volume-conservative piecewise-constant horizontal refinement."""
    bsz, n_ch, nz, height, width = state.shape
    v = torch.broadcast_to(volumes, (bsz, 1, nz, height, width))
    x_f = state.repeat_interleave(factor, dim=-2).repeat_interleave(factor, dim=-1)
    v_f = (v / float(factor * factor)).repeat_interleave(factor, dim=-2).repeat_interleave(factor, dim=-1)
    return x_f, v_f
