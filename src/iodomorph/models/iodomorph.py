"""Full IodoMORPH architecture implementing Algorithm 1 and all 8 Table VI ablations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import IodoMORPHConfig
from ..constants import LAMBDA_129_PER_DAY
from ..data.schema import PointObservationBatch
from ..physics.projection import ConservativeProjection, compute_inventory, compute_mce
from .decoders import SupportAwareProbabilisticDecoders
from .dual_isotope import DualIsotopeModule
from .encoder import MultiResolutionEvidenceEncoder
from .flow_matching import ConditionalFlowMatchingAssimilator
from .hydro_attention import DirectionalHydrologicalAttention
from .koopman import KoopmanSpectralMemory
from .router import RedoxOrganicRegimeRouter
from .species_switching import SpeciesSwitchingOperator
from .spectral_operator import CoupledLocalLandscapeOperator
from .volatilization import VolatilizationBoundaryGateway


@dataclass
class IodoMORPHOutput:
    """Complete structured digital-twin forecast output (Algorithm 1, Line 13)."""

    state_particles: torch.Tensor            # (M, B, 5, Nz, H, W) projected (or unprojected if ablated)
    state_mean: torch.Tensor                 # (B, 5, Nz, H, W)
    state_std: torch.Tensor                  # (B, 5, Nz, H, W)
    state_proposed_mean: torch.Tensor        # (B, 5, Nz, H, W) pre-projection proposal X_tilde
    regime_map: torch.Tensor                 # (B, K, Nz, H, W) soft geochemical regime probabilities
    species_fractions_mean: torch.Tensor     # (B, 5, Nz, H, W)
    species_fractions_std: torch.Tensor      # (B, 5, Nz, H, W)
    boundary_fluxes: dict[str, torch.Tensor] # D, W, L, V, E, soil_vol_map, canopy_vol_map
    topsoil_decoded: dict[str, torch.Tensor] # Student-t log params & physical ensemble
    profile_decoded: dict[str, torch.Tensor] # Full depth profile & integral
    pci: torch.Tensor                        # (B,) Projection-Correction Index (Eq. 26)
    mce: torch.Tensor                        # (B,) Pre-projection Mass-Closure Error % (Eq. 29)
    koopman_tau_days: torch.Tensor | None    # (B, d_K) diagnostic slow time scales
    koopman_spectral_radius: torch.Tensor | None
    aux_losses: dict[str, torch.Tensor]      # fm, reg, koopman, diag_dom, cons
    isotope_output: dict[str, Any] | None = None


class IodoMORPH(nn.Module):
    """IodoMORPH: Regime-Adaptive Neural Operator Digital Twin for Forest Iodine Cycling."""

    def __init__(self, config: IodoMORPHConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or IodoMORPHConfig()
        c = self.cfg

        # 1. Multi-resolution evidence encoder (Sec. III.A)
        self.encoder = MultiResolutionEvidenceEncoder(
            n_species=c.n_species,
            n_forcing=c.n_forcing,
            d_local=c.d_local,
            d_landscape=c.d_landscape,
            n_sources=c.n_sources,
            n_fourier_freqs=c.coord_fourier_freqs,
        )

        # 2. Redox-organic regime router (Sec. III.B)
        self.router = RedoxOrganicRegimeRouter(
            d_local=c.d_local,
            n_regimes=c.n_regimes,
        )

        # 3. Conditional flow-matching state assimilator (Sec. III.H)
        self.assimilator = ConditionalFlowMatchingAssimilator(
            d_local=c.d_local,
            flow_width=c.flow_width,
            n_forcing=c.n_forcing,
            use_flow_matching=c.use_flow_matching,
            ode_steps=c.flow_ode_steps,
        )

        # 4. Coupled local-landscape morphing neural operator (Sec. III.C)
        self.operator = CoupledLocalLandscapeOperator(
            d_local=c.d_local,
            d_landscape=c.d_landscape,
            n_local_blocks=c.n_local_blocks,
            n_landscape_blocks=c.n_landscape_blocks,
            local_modes=c.local_modes,
            landscape_modes=c.landscape_modes,
            n_regimes=c.n_regimes,
            n_forcing=c.n_forcing,
            use_morphing=c.use_regime_morphing,
            dropout=c.dropout,
        )

        # 5. Koopman spectral memory (Sec. III.D)
        self.koopman = (
            KoopmanSpectralMemory(
                d_local=c.d_local,
                koopman_dim=c.koopman_dim,
                n_regimes=c.n_regimes,
                n_forcing=c.n_forcing,
            )
            if c.use_koopman
            else None
        )

        # 6. Directional hydrological transport attention (Sec. III.E)
        self.hydro_attn = (
            DirectionalHydrologicalAttention(
                d_local=c.d_local,
                n_heads=c.hydro_heads,
                n_regimes=c.n_regimes,
            )
            if c.use_directional_attention
            else None
        )

        # 7. Species-switching operator (Sec. III.F)
        self.species_op = (
            SpeciesSwitchingOperator(
                d_local=c.d_local,
                n_species=c.n_species,
            )
            if c.use_species_switching
            else None
        )

        # Field-to-stock proposal head: predicts total cell iodine concentration multiplier & direct species delta
        self.total_stock_head = nn.Sequential(
            nn.Conv3d(c.d_local, c.d_local // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(c.d_local // 2, 1, kernel_size=1),
        )
        nn.init.zeros_(self.total_stock_head[-1].weight)
        nn.init.zeros_(self.total_stock_head[-1].bias)

        self.direct_species_head = nn.Sequential(
            nn.Conv3d(c.d_local, c.d_local // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(c.d_local // 2, c.n_species, kernel_size=1),
        )
        nn.init.zeros_(self.direct_species_head[-1].weight)
        nn.init.zeros_(self.direct_species_head[-1].bias)

        # 8. Atmosphere-canopy-soil volatilization & boundary gateway (Sec. III.G)
        self.vol_gateway = VolatilizationBoundaryGateway(
            d_local=c.d_local,
            use_volatilization=c.use_volatilization_gateway,
        )

        # 9. Dual-isotope shared dynamics & ratio head (Sec. III.I)
        self.dual_isotope = DualIsotopeModule(
            d_local=c.d_local,
            adapter_rank=c.isotope_adapter_rank,
            use_sharing=c.use_isotope_sharing,
        )

        # 10. Differentiable conservative finite-volume projection (Sec. III.J)
        self.projection = ConservativeProjection(tol=c.projection_tol)

        # Learnable equilibrium budget calibration head for static spatial/profile reconstruction
        # Maps [log1p(D+W), log1p(L+V+E), h_global] -> equilibrium log-multiplier around prior stock
        self.eq_budget_head = nn.Sequential(
            nn.Linear(c.d_local + 2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.eq_budget_head[-1].weight)
        nn.init.zeros_(self.eq_budget_head[-1].bias)

        # 11. Support-aware probabilistic decoders (Sec. III.K)
        self.decoders = SupportAwareProbabilisticDecoders(
            d_local=c.d_local,
            n_species=c.n_species,
        )

    def _evolve_single_isotope_particles(
        self,
        state_t: torch.Tensor,
        h_particles: torch.Tensor,
        h_land: torch.Tensor,
        a_0: torch.Tensor,
        rho: torch.Tensor,
        forcing: torch.Tensor,
        volumes: torch.Tensor,
        dt_days: torch.Tensor,
        isotope: int = 127,
        external_source: torch.Tensor | None = None,
        topo_grad: torch.Tensor | None = None,
        canopy_extra: torch.Tensor | None = None,
        z_coords: torch.Tensor | None = None,
        zero_net_forcing: bool = False,
        static_equilibrium: bool = False,
    ) -> dict[str, Any]:
        """Execute Algorithm 1 lines 4-10 for M posterior particles of a given isotope."""
        m_ens, bsz, _, nz, height, width = h_particles.shape
        mb = m_ens * bsz

        # Flatten (M, B) -> M*B for vectorized parallel operator evaluation
        h_flat = h_particles.reshape(mb, *h_particles.shape[2:])
        h_land_rep = h_land.unsqueeze(0).expand(m_ens, -1, -1, -1, -1, -1).reshape(mb, *h_land.shape[1:])
        a_rep = a_0.unsqueeze(0).expand(m_ens, -1, -1, -1, -1, -1).reshape(mb, *a_0.shape[1:])
        rho_rep = rho.unsqueeze(0).expand(m_ens, -1, -1, -1, -1, -1).reshape(mb, *rho.shape[1:])
        f_rep = forcing.unsqueeze(0).expand(m_ens, -1, -1, -1, -1, -1).reshape(mb, *forcing.shape[1:])
        v_rep = volumes.unsqueeze(0).expand(m_ens, -1, -1, -1, -1, -1).reshape(mb, *volumes.shape[1:])
        x_prev_rep = state_t.unsqueeze(0).expand(m_ens, -1, -1, -1, -1, -1).reshape(mb, *state_t.shape[1:])
        dt_rep = dt_days.unsqueeze(0).expand(m_ens, -1).reshape(mb)
        tg_rep = (
            topo_grad.unsqueeze(0).expand(m_ens, -1, -1, -1, -1).reshape(mb, *topo_grad.shape[1:])
            if topo_grad is not None
            else None
        )
        can_rep = (
            canopy_extra.unsqueeze(0).expand(m_ens, -1, -1, -1, -1).reshape(mb, *canopy_extra.shape[1:])
            if canopy_extra is not None
            else None
        )
        ext_rep = (
            external_source.unsqueeze(0).expand(m_ens, -1, -1, -1, -1, -1).reshape(mb, *external_source.shape[1:])
            if external_source is not None
            else None
        )

        # Domain-averaged forcing summary (scaled for FiLM/Koopman)
        f_summary = torch.tanh(f_rep.mean(dim=(2, 3, 4)) / 25.0)

        # Apply isotope-specific low-rank adapter before operator (keeps 127I/129I separate)
        h_adapted = self.dual_isotope.adapt_features(h_flat, isotope=isotope)

        # Line 5: Local + landscape regime-morphing neural operator (Eq. 11)
        h_fast, _ = self.operator(h_adapted, h_land_rep, rho_rep, dt_rep, f_summary)

        # Line 6: Koopman slow-memory propagation (Eq. 13)
        if self.koopman is not None:
            k_out = self.koopman(h_fast, h_adapted, rho_rep, dt_rep, f_summary)
            h_evolved = k_out["h_fused"]
            k_stab_loss = k_out["stability_loss"]
            tau_days = k_out["tau_days"].reshape(m_ens, bsz, -1).mean(dim=0)
            spec_rad = k_out["spectral_radius"].reshape(m_ens, bsz).mean(dim=0)
        else:
            h_evolved = h_fast
            k_stab_loss = torch.tensor(0.0, device=state_t.device, dtype=torch.float32)
            tau_days = None
            spec_rad = None

        # Line 7a: Directional hydrological transport attention (Eq. 15)
        if self.hydro_attn is not None:
            h_evolved = self.hydro_attn(h_evolved, rho_rep, f_rep, topo_grad=tg_rep, z_coords=z_coords)

        # Line 7b: Propose cell total iodine and apply species-switching operator (Eqs. 16-17)
        x_prev_tot = x_prev_rep.sum(dim=1, keepdim=True).clamp_min(1e-8)  # (MB, 1, Nz, H, W)
        p_prev = x_prev_rep / x_prev_tot

        if self.species_op is not None:
            p_plus, _, diag_dom_loss = self.species_op(p_prev, h_evolved, f_rep, dt_rep)
            # Residual log-multiplier on cell total iodine keeps proposals strictly near physical scale
            delta_log_tot = 3.5 * torch.tanh(self.total_stock_head(h_evolved))
            x_tot_prop = x_prev_tot * torch.exp(delta_log_tot)
            x_tilde = x_tot_prop * p_plus
        else:
            diag_dom_loss = torch.tensor(0.0, device=state_t.device, dtype=torch.float32)
            delta_log_sp = 3.5 * torch.tanh(self.direct_species_head(h_evolved))
            x_tilde = x_prev_rep.clamp_min(1e-8) * torch.exp(delta_log_sp)

        # Line 8: Evaluate deposition, volatilization, drainage, and lateral boundary gates
        if zero_net_forcing:
            zeros_b = torch.zeros(mb, device=state_t.device, dtype=torch.float32)
            zeros_hw = torch.zeros((mb, height, width), device=state_t.device, dtype=torch.float32)
            bflux = {
                "deposition": zeros_b,
                "weathering": zeros_b,
                "leaching": zeros_b,
                "volatilization": zeros_b,
                "lateral_export": zeros_b,
                "soil_vol_map": zeros_hw,
                "canopy_vol_map": zeros_hw,
                "canopy_capture": zeros_hw,
            }
        else:
            bflux = self.vol_gateway(
                h_evolved, f_rep, v_rep, dt_rep, canopy_extra=can_rep, topo_grad=tg_rep
            )

        # Line 9: Apply isotope-specific external forcing and analytical 129I decay (FP32)
        x_tilde_fp32, decay_factor = self.dual_isotope.apply_source_and_decay(
            x_tilde, dt_rep, isotope=isotope, external_source=ext_rep
        )

        # Compute exact target inventory B_{t+dt} from Eq. (5)-(6) in FP32
        with torch.amp.autocast(device_type=state_t.device.type, enabled=False):
            b_prev = compute_inventory(x_prev_rep, v_rep)
            ext_mass = (
                compute_inventory(ext_rep.float().clamp_min(0.0) * dt_rep.float().view(mb, 1, 1, 1, 1), v_rep)
                if ext_rep is not None
                else torch.zeros_like(b_prev)
            )
            if isotope == 129:
                dep_total = ext_mass
                weath = torch.zeros_like(b_prev)
            else:
                dep_total = bflux["deposition"] + ext_mass
                weath = bflux["weathering"]

            decay_loss = (1.0 - decay_factor) * b_prev if isotope == 129 else torch.zeros_like(b_prev)
            b_proposed = compute_inventory(x_tilde_fp32, v_rep)

            raw_l = bflux["leaching"].clamp_min(0.0)
            raw_v = bflux["volatilization"].clamp_min(0.0)
            raw_e = bflux["lateral_export"].clamp_min(0.0)
            raw_sum = raw_l + raw_v + raw_e

            if static_equilibrium and isotope == 127:
                # Steady-state equilibrium inventory predicted from boundary fluxes + global features
                h_glob = h_evolved.float().mean(dim=(2, 3, 4))  # (MB, d_local)
                flux_feat = torch.stack(
                    [torch.log1p((dep_total + weath).clamp_min(0.0)), torch.log1p(raw_sum.clamp_min(0.0))], dim=-1
                )
                eq_log_mult = 3.0 * torch.tanh(self.eq_budget_head(torch.cat([h_glob, flux_feat], dim=-1)).squeeze(-1))
                b_target = b_prev * torch.exp(eq_log_mult)
                leach_eff = raw_l
                volat_eff = raw_v
                lat_eff = raw_e
                bflux = {
                    **bflux,
                    "deposition": dep_total,
                    "weathering": weath,
                    "leaching": leach_eff,
                    "volatilization": volat_eff,
                    "lateral_export": lat_eff,
                    "decay_loss": decay_loss,
                }
                mce_mb = 100.0 * (b_proposed - b_target).abs() / (b_target.abs() + 1e-6)
            else:
                b_available = (b_prev + dep_total + weath - decay_loss).clamp_min(0.0)
                if isotope == 129:
                    sink_frac = (-torch.expm1(-raw_sum * 0.01)).clamp(0.0, 0.9)
                    eff_sum = b_available * sink_frac
                else:
                    sink_frac = (-torch.expm1(-raw_sum / (b_available + 1e-6))).clamp(0.0, 0.95)
                    eff_sum = b_available * sink_frac

                scale_sinks = eff_sum / (raw_sum + 1e-12)
                leach_eff = raw_l * scale_sinks
                volat_eff = raw_v * scale_sinks
                lat_eff = raw_e * scale_sinks
                bflux = {
                    **bflux,
                    "deposition": dep_total,
                    "weathering": weath,
                    "leaching": leach_eff,
                    "volatilization": volat_eff,
                    "lateral_export": lat_eff,
                    "decay_loss": decay_loss,
                }
                b_target = (b_available - (leach_eff + volat_eff + lat_eff)).clamp_min(0.0)
                mce_mb = compute_mce(
                    b_prev=b_prev,
                    b_proposed=b_proposed,
                    deposition=dep_total,
                    weathering=weath,
                    leaching=leach_eff,
                    volatilization=volat_eff,
                    lateral_export=lat_eff,
                    decay_loss=decay_loss,
                )
            # Pre-projection relative conservation penalty L_cons (Sec. III.L)
            cons_loss = ((b_proposed - b_target) / (b_target.abs() + 1e-4)).pow(2).mean()

            # Line 10: Differentiable conservative finite-volume projection (Eq. 25)
            if self.cfg.use_conservative_projection:
                x_star_fp32, pci_mb = self.projection(
                    x_tilde=x_tilde_fp32,
                    volumes=v_rep,
                    target_inventory=b_target,
                    confidence_field=a_rep,
                )
            else:
                # Ablation (- conservative projection): retain balance loss but do not project
                x_star_fp32 = x_tilde_fp32
                pci_mb = torch.zeros(mb, device=state_t.device, dtype=torch.float32)

        return {
            "x_star": x_star_fp32.reshape(m_ens, bsz, *state_t.shape[1:]),
            "x_tilde": x_tilde_fp32.reshape(m_ens, bsz, *state_t.shape[1:]),
            "h_evolved": h_evolved.reshape(m_ens, bsz, *h_evolved.shape[1:]),
            "pci": pci_mb.reshape(m_ens, bsz).mean(dim=0),
            "mce": mce_mb.reshape(m_ens, bsz).mean(dim=0),
            "cons_loss": cons_loss,
            "koopman_loss": k_stab_loss,
            "diag_dom_loss": diag_dom_loss,
            "tau_days": tau_days,
            "spectral_radius": spec_rad,
            "boundary_fluxes": {
                k: v.reshape(m_ens, bsz, *v.shape[1:]).mean(dim=0)
                for k, v in {**bflux, "deposition": dep_total, "decay_loss": decay_loss}.items()
            },
        }

    def forward(
        self,
        state_t: torch.Tensor,
        forcing: torch.Tensor,
        volumes: torch.Tensor,
        dt_days: torch.Tensor | float,
        forcing_mask: torch.Tensor | None = None,
        obs_info_field: torch.Tensor | None = None,
        source_id: torch.Tensor | None = None,
        topo_grad: torch.Tensor | None = None,
        canopy_extra: torch.Tensor | None = None,
        z_coords: torch.Tensor | None = None,
        dz: torch.Tensor | None = None,
        t_days: torch.Tensor | None = None,
        points: PointObservationBatch | None = None,
        n_samples: int | None = None,
        state_next_for_fm: torch.Tensor | None = None,
        state_t_129: torch.Tensor | None = None,
        external_source_129: torch.Tensor | None = None,
        zero_net_forcing: bool = False,
        static_equilibrium: bool = False,
    ) -> IodoMORPHOutput:
        """Run Algorithm 1: encode -> route -> assimilate -> evolve -> project -> decode."""
        bsz = state_t.shape[0]
        device = state_t.device
        if not isinstance(dt_days, torch.Tensor):
            dt_vec = torch.full((bsz,), float(dt_days), device=device, dtype=torch.float32)
        else:
            dt_vec = dt_days.to(device=device, dtype=torch.float32).reshape(bsz)

        m_ens = n_samples if n_samples is not None else (
            self.cfg.flow_samples_train if self.training else self.cfg.flow_samples_test
        )

        # Step 1: Multi-resolution evidence encoder (Eq. 7-8)
        h_local, h_land, a_0 = self.encoder(
            state_obs=state_t,
            forcing=forcing,
            forcing_mask=forcing_mask,
            obs_info_field=obs_info_field,
            source_id=source_id,
            z_coords=z_coords,
            t_days=t_days,
            points=points,
        )

        # Step 2: Redox-organic regime router (Eq. 9)
        rho, reg_loss = self.router(h_local, forcing)

        # Step 3: Conditional flow-matching assimilation (Eq. 20 / eq:flowmatching)
        xi_target = None
        if state_next_for_fm is not None and self.training:
            with torch.no_grad():
                xi_target, _, _ = self.encoder(
                    state_obs=state_next_for_fm,
                    forcing=forcing,
                    forcing_mask=forcing_mask,
                    obs_info_field=torch.ones_like(a_0),
                    source_id=source_id,
                    z_coords=z_coords,
                    t_days=t_days,
                )
        fm_loss = self.assimilator.flow_matching_loss(h_local, a_0, forcing, xi_target=xi_target)
        h_particles = self.assimilator.sample_posterior(h_local, a_0, forcing, n_samples=m_ens)

        # Steps 4-10: Evolve 127I posterior ensemble
        out_127 = self._evolve_single_isotope_particles(
            state_t=state_t,
            h_particles=h_particles,
            h_land=h_land,
            a_0=a_0,
            rho=rho,
            forcing=forcing,
            volumes=volumes,
            dt_days=dt_vec,
            isotope=127,
            topo_grad=topo_grad,
            canopy_extra=canopy_extra,
            z_coords=z_coords,
            zero_net_forcing=zero_net_forcing,
            static_equilibrium=static_equilibrium,
        )

        # Step 11: Support-aware probabilistic decoders (Eq. 27)
        topsoil_dec = self.decoders.decode_topsoil_raster(out_127["x_star"], out_127["h_evolved"])
        profile_dec = self.decoders.decode_depth_profile(out_127["x_star"], out_127["h_evolved"], dz=dz)

        # Optional dual-isotope 129I branch (strictly no 129I leakage into 127I above!)
        iso_out = None
        if state_t_129 is not None:
            # Encode 129I state through same encoder, normalized by its scale for clean latent representation
            scale_129 = state_t_129.amax(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-12)
            h_129, h_land_129, a_129 = self.encoder(
                state_obs=state_t_129 / scale_129,
                forcing=forcing,
                forcing_mask=forcing_mask,
                obs_info_field=obs_info_field,
                source_id=source_id,
                z_coords=z_coords,
                t_days=t_days,
            )
            h_129_particles = self.assimilator.sample_posterior(h_129, a_129, forcing, n_samples=m_ens)
            out_129 = self._evolve_single_isotope_particles(
                state_t=state_t_129,
                h_particles=h_129_particles,
                h_land=h_land_129,
                a_0=a_129,
                rho=rho,
                forcing=forcing,
                volumes=volumes,
                dt_days=dt_vec,
                isotope=129,
                external_source=external_source_129,
                topo_grad=topo_grad,
                canopy_extra=canopy_extra,
                z_coords=z_coords,
                zero_net_forcing=zero_net_forcing,
            )
            ratio_info = self.dual_isotope.compute_ratio(out_127["x_star"], out_129["x_star"], volumes)
            iso_out = {
                "state_129_particles": out_129["x_star"],
                "state_129_mean": out_129["x_star"].mean(dim=0),
                "pci_129": out_129["pci"],
                **ratio_info,
            }

        x_particles = out_127["x_star"]
        return IodoMORPHOutput(
            state_particles=x_particles,
            state_mean=x_particles.mean(dim=0),
            state_std=x_particles.std(dim=0, unbiased=False),
            state_proposed_mean=out_127["x_tilde"].mean(dim=0),
            regime_map=rho,
            species_fractions_mean=profile_dec["species_frac_mean"],
            species_fractions_std=profile_dec["species_frac_std"],
            boundary_fluxes=out_127["boundary_fluxes"],
            topsoil_decoded=topsoil_dec,
            profile_decoded=profile_dec,
            pci=out_127["pci"],
            mce=out_127["mce"],
            koopman_tau_days=out_127["tau_days"],
            koopman_spectral_radius=out_127["spectral_radius"],
            aux_losses={
                "fm": fm_loss,
                "reg": reg_loss,
                "koopman": out_127["koopman_loss"],
                "diag_dom": out_127["diag_dom_loss"],
                "cons": out_127["cons_loss"],
            },
            isotope_output=iso_out,
        )
