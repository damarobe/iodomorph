"""Generate high-resolution visual figures for the IodoMORPH GitHub README and tutorial.

Reads:
  - results/frozen_study_results.json
  - data_real/ukts/I_v1.tif (if present)

Writes:
  - docs/assets/iodomorph_architecture.png
  - docs/assets/ukts_real_iodine_map.png
  - docs/assets/benchmark_comparison.png
  - docs/assets/ablation_and_robustness.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
FROZEN = json.loads((ROOT / "results" / "frozen_study_results.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.dpi": 240,
})


def _box(ax, x, y, w, h, title, body, header_color, body_color="#F8FAFC", num=None):
    outer = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor=body_color, edgecolor="#1E293B", linewidth=1.2, zorder=2
    )
    ax.add_patch(outer)
    hh = min(0.37, h * 0.31)
    header = FancyBboxPatch(
        (x, y + h - hh), w, hh, boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor=header_color, edgecolor="#1E293B", linewidth=1.0, zorder=3
    )
    ax.add_patch(header)
    ax.add_patch(patches.Rectangle((x, y + h - hh), w, hh * 0.45, facecolor=header_color, edgecolor="none", zorder=3))
    ax.plot([x, x + w], [y + h - hh, y + h - hh], color="#1E293B", lw=0.9, zorder=4)

    tx = x + 0.14
    if num is not None:
        circ = patches.Circle((x + 0.22, y + h - hh / 2), 0.135, facecolor="#FACC15", edgecolor="#1E293B", lw=0.9, zorder=5)
        ax.add_patch(circ)
        ax.text(x + 0.22, y + h - hh / 2, str(num), ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F172A", zorder=6)
        tx = x + 0.43

    ax.text(tx, y + h - hh / 2, title, ha="left", va="center", fontsize=8.0, fontweight="bold", color="#FFFFFF", zorder=6)
    ax.text(x + w / 2, y + (h - hh) / 2, body, ha="center", va="center", fontsize=7.4, color="#1E293B", linespacing=1.32, zorder=5)


def _arrow(ax, x1, y1, x2, y2, color="#1E293B", rad=0.0, ls="-", lw=1.5):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6.5,head_width=3.8",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=7
    )
    ax.add_patch(arr)


def _poly_arrow(ax, pts, color="#1E293B", ls="-", lw=1.5):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], color=color, ls=ls, lw=lw, zorder=6)
    _arrow(ax, xs[-2], ys[-2], xs[-1], ys[-1], color=color, ls=ls, lw=lw)


def make_architecture_diagram() -> None:
    fig, ax = plt.subplots(figsize=(14.6, 8.6))
    ax.set_xlim(0, 14.6)
    ax.set_ylim(0, 8.6)
    ax.axis("off")

    ax.text(7.3, 8.32, "IodoMORPH: Regime-Adaptive Neural-Operator Digital Twin (Algorithm 1)",
            ha="center", va="center", fontsize=14, fontweight="bold", color="#0F172A")
    ax.text(7.3, 7.98, "5-Species Forest Iodine Field  X(r, z, t) = [ I-,  IO3-,  I_orgL,  I_orgS,  I_vol ]   |   13 Environmental Forcings  u(r, z, t)",
            ha="center", va="center", fontsize=9.2, color="#475569")

    # Stage containers with generous inter-stage routing corridors
    groups = [
        (0.25, 5.45, 14.1, 2.25, "#EFF6FF", "#93C5FD", "STAGE 1: OBSERVATION ENCODING & PROBABILISTIC ASSIMILATION"),
        (0.25, 2.75, 14.1, 2.25, "#FFF7ED", "#FDBA74", "STAGE 2: REGIME-ADAPTIVE MULTISCALE EVOLUTION OPERATOR (PER POSTERIOR PARTICLE m = 1..M)"),
        (0.25, 0.22, 14.1, 2.08, "#ECFDF5", "#6EE7B7", "STAGE 3: DUAL-ISOTOPE CLOSURE, CONSERVATION AUDIT & SUPPORT-AWARE DECODING"),
    ]
    for gx, gy, gw, gh, fc, ec, lbl in groups:
        ax.add_patch(FancyBboxPatch((gx, gy), gw, gh, boxstyle="round,pad=0.02,rounding_size=0.14",
                                    facecolor=fc, edgecolor=ec, lw=1.1, ls="--", zorder=0))
        ax.text(gx + 0.16, gy + gh - 0.15, lbl, ha="left", va="top", fontsize=7.6, fontweight="bold", color="#334155", zorder=1)

    # Row 1
    _box(ax, 0.45, 5.65, 2.65, 1.65, "SPARSE OBSERVATIONS",
         "UKTS 500-m rasters, BGS\nrecords, forest profiles,\nincubations, masks m_n,\n13 forcings u (pH, SOC, Eh...)",
         "#1D4ED8", num=1)
    _box(ax, 3.55, 5.65, 3.05, 1.65, "MULTI-RES ENCODER",
         "Fourier (x,y), log-depth z,\nseasonal harmonics, density-\nnormalized point splatting ->\nLocal H_0, Land H_L, Info a_0",
         "#1E40AF", num=2)
    _box(ax, 7.05, 5.65, 3.25, 1.65, "FLOW-MATCHING ASSIMILATOR",
         "Residual OT Conditional Flow\ndxi/dtau = v_theta(xi, tau, c_obs)\nHeun ODE integration ->\nM posterior latent particles",
         "#6D28D9", num=3)
    _box(ax, 10.75, 5.65, 3.40, 1.65, "REDOX-ORGANIC ROUTER",
         "Unsupervised K=5 soft weights\nrho_k(r,z,t) (oxic, reducing,\norganic, flushed, volatile)\n+ entropy & 3D TV smoothness",
         "#B45309", num=4)

    _arrow(ax, 3.12, 6.47, 3.53, 6.47)
    _arrow(ax, 6.62, 6.47, 7.03, 6.47)
    # Clean orthogonal bus from Encoder (2) underneath Assimilator (3) to Router (4)
    _poly_arrow(ax, [(5.07, 5.63), (5.07, 5.30), (12.45, 5.30), (12.45, 5.63)], color="#B45309", lw=1.4)

    # Row 2
    _box(ax, 0.45, 2.95, 3.08, 1.65, "MORPHING SPECTRAL FNO",
         "Coupled local + landscape FNO\nR_eff(k) = sum_k rho_k R^(k)(k)\nResolution-independent modes,\nFiLM(dt, u), geo cross-attn",
         "#C2410C", num=5)
    _box(ax, 3.96, 2.95, 3.08, 1.65, "KOOPMAN SLOW MEMORY",
         "Low-pass slow latent z_t\nMatrix exp: z_{t+dt}=exp(A dt)z_t\nRe(lambda_j) < 0 stability +\ntime scales tau_j = -1/Re(lambda_j)",
         "#9A3412", num=6)
    _box(ax, 7.47, 2.95, 3.08, 1.65, "DIRECTIONAL HYDRO ATTN",
         "3D 7-neighbor physical stencil\nRegime-conditioned biases:\ndownward leaching, lateral\nflow, upward root uptake",
         "#0369A1", num=7)
    _box(ax, 10.98, 2.95, 3.17, 1.65, "SPECIES & VOLATILIZATION",
         "5x5 Markov transition matrix\nI- <-> IO3- <-> orgL <-> orgS\n+ canopy/soil volatilization\n& leaching boundary gates",
         "#0F766E", num=8)

    # Clean corridor connectors Stage 1 -> Stage 2
    _poly_arrow(ax, [(8.67, 5.63), (8.67, 5.18), (1.75, 5.18), (1.75, 4.62)], color="#6D28D9", lw=1.5)
    _poly_arrow(ax, [(12.80, 5.63), (12.80, 5.08), (2.25, 5.08), (2.25, 4.62)], color="#B45309", ls="--", lw=1.4)
    ax.text(5.75, 5.20, "Posterior particles H^(m)", fontsize=7.2, fontweight="bold", color="#6D28D9",
            ha="center", va="bottom", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
    ax.text(9.85, 5.05, "Regime weights rho_k", fontsize=7.2, fontweight="bold", color="#B45309",
            ha="center", va="top", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))

    _arrow(ax, 3.55, 3.78, 3.94, 3.78)
    _arrow(ax, 7.06, 3.78, 7.45, 3.78)
    _arrow(ax, 10.57, 3.78, 10.96, 3.78)

    # Row 3 (taller boxes with cleanly wrapped 3-line text)
    _box(ax, 0.45, 0.42, 4.25, 1.48, "DUAL-ISOTOPE OPERATOR (127I / 129I)",
         "Shared dynamics + rank-8 isotope adapters\nAnalytical 129I decay exp(-lambda_129 dt)\nFP32 ratio R_I = B^(129)/(B^(127)+eps) [no leakage]",
         "#047857", num=9)
    _box(ax, 5.15, 0.42, 4.40, 1.48, "CONSERVATIVE FINITE-VOLUME PROJECTION",
         "Differentiable FP32/FP64 weighted water-filling\nExact IFT backward: X* >= 0,  a^T X* = B_target\nAudits pre-projection MCE & PCI repair index",
         "#065F46", num=10)
    _box(ax, 10.00, 0.42, 4.15, 1.48, "SUPPORT-AWARE PROBABILISTIC DECODERS",
         "Topsoil rasters, depth integrals, speciation fractions\nLog-Student-t & left-censored BDL likelihoods\nOutputs: posterior mean, PICP_95, rho, tau_j, PCI",
         "#1E293B", num=11)

    # Clean orthogonal connector Stage 2 -> Stage 3 in dedicated corridor (y = 2.52)
    _poly_arrow(ax, [(12.56, 2.93), (12.56, 2.52), (2.57, 2.52), (2.57, 1.92)], color="#0F766E", lw=1.5)
    ax.text(7.30, 2.54, "Evolved 5-species proposals & boundary fluxes (D, W, L, V, E)", fontsize=7.2,
            fontweight="bold", color="#0F766E", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))

    _arrow(ax, 4.72, 1.16, 5.13, 1.16)
    _arrow(ax, 9.57, 1.16, 9.98, 1.16)

    plt.tight_layout(pad=0.3)
    fig.savefig(ASSETS / "iodomorph_architecture.png", bbox_inches="tight")
    plt.close(fig)


def make_ukts_map() -> None:
    tif_path = ROOT / "data_real" / "ukts" / "I_v1.tif"
    if not tif_path.exists():
        print(f"Skipping UKTS map: {tif_path} not found")
        return
    import rasterio

    with rasterio.open(tif_path) as src:
        arr = src.read(1)[::4, ::4].astype(np.float64)
        nodata = src.nodata
    valid = np.isfinite(arr) & (arr > 0)
    if nodata is not None:
        valid &= (arr != nodata)

    ys, xs = np.where(valid)
    y0, y1 = max(0, ys.min() - 10), min(arr.shape[0], ys.max() + 10)
    x0, x1 = max(0, xs.min() - 10), min(arr.shape[1], xs.max() + 10)
    sub = arr[y0:y1, x0:x1]
    vsub = valid[y0:y1, x0:x1]
    log_i = np.full_like(sub, np.nan)
    log_i[vsub] = np.log10(sub[vsub])

    h, w = sub.shape
    block_map = np.full((h, w), np.nan)
    n_folds = 5
    edges = np.linspace(0, h, n_folds + 1).astype(int)
    buf = 3
    for f in range(n_folds):
        r0 = edges[f] + (buf if f > 0 else 0)
        r1 = edges[f + 1] - (buf if f < n_folds - 1 else 0)
        m = np.zeros((h, w), dtype=bool)
        m[r0:r1, :] = True
        block_map[m & vsub] = f

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.15, 1.15, 1.05]})

    cmap1 = plt.cm.viridis.copy()
    cmap1.set_bad("#F1F5F9")
    im1 = axes[0].imshow(log_i, cmap=cmap1, vmin=0.0, vmax=1.55, aspect="equal")
    axes[0].set_title("A. Real BGS UKTS Topsoil Iodine\n(500-m GeoTIFF, 672,267 valid pixels)")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    cbar1 = fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    cbar1.set_label(r"$\log_{10}(\mathrm{Total\ I\ [mg\ kg^{-1}]})$")

    cmap2 = plt.cm.Set2.copy()
    cmap2.set_bad("#F1F5F9")
    axes[1].imshow(block_map, cmap=cmap2, vmin=0, vmax=4, aspect="equal", interpolation="nearest")
    axes[1].set_title("B. Leakage-Controlled 5-Fold Spatial\nBlocks (Contiguous + >=4 km Buffers)")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    for f in range(n_folds):
        yc = 0.5 * (edges[f] + edges[f + 1])
        axes[1].text(w * 0.04, yc, f"Fold {f+1}", fontsize=8.3, fontweight="bold",
                     color="#0F172A", bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#64748B", alpha=0.92))
    for f in range(1, n_folds):
        axes[1].axhline(edges[f], color="#DC2626", lw=1.2, ls="--")

    covs = ["log1p(Br)", "log1p(Se)", "SiO2", "log1p(Coast dist.)"]
    corrs = [0.747, 0.547, -0.533, -0.242]
    colors = ["#0D9488" if c > 0 else "#D97706" for c in corrs]
    y_pos = np.arange(len(covs))
    bars = axes[2].barh(y_pos, corrs, color=colors, edgecolor="#1E293B", height=0.52)
    axes[2].axvline(0, color="#334155", lw=1.0)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(covs, fontweight="bold")
    axes[2].invert_yaxis()
    axes[2].set_xlim(-0.88, 1.02)
    axes[2].set_xlabel("Pearson r with log(Topsoil I)")
    axes[2].set_title("C. Real Geochemical Controls\n(Co-Registered UKTS Elements)")
    axes[2].grid(axis="x", ls=":", alpha=0.6)
    for bar, val in zip(bars, corrs):
        ha = "left" if val > 0 else "right"
        dx = 0.03 if val > 0 else -0.03
        axes[2].text(val + dx, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}",
                     va="center", ha=ha, fontsize=8.8, fontweight="bold", color="#0F172A")

    fig.suptitle("Open-Access UK Topsoil Iodine Field (Contains BGS Materials © UKRI 2023)", fontsize=12.2, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(ASSETS / "ukts_real_iodine_map.png", bbox_inches="tight")
    plt.close(fig)


def make_benchmark_comparison() -> None:
    tm = FROZEN["table_main"]
    ts = FROZEN["table_spec"]
    ti = FROZEN["table_isotope"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.1))

    # Panel A: Table IV UKTS MAE & BGS External MAE
    ax = axes[0, 0]
    methods = list(tm.keys())
    x = np.arange(len(methods))
    w = 0.38
    ukts_m = [tm[m]["ukts_mae"][0] for m in methods]
    bgs_m = [tm[m]["bgs_mae"][0] for m in methods]
    c_u = ["#0F766E" if m == "IodoMORPH" else "#64748B" for m in methods]
    c_b = ["#14B8A6" if m == "IodoMORPH" else "#CBD5E1" for m in methods]
    ax.bar(x - w / 2, ukts_m, width=w, color=c_u, edgecolor="#1E293B", label="UKTS 500-m MAE (5 blocks)")
    ax.bar(x + w / 2, bgs_m, width=w, color=c_b, edgecolor="#1E293B", label="BGS CR/03/004N ext. MAE (94 pubs)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=32, ha="right", fontsize=8.3)
    ax.set_ylabel("MAE (mg kg$^{-1}$)  [lower is better]")
    ax.set_title("A. Real Spatial & Cross-Source Benchmarks (Table IV)")
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax.grid(axis="y", ls=":", alpha=0.6)
    ax.set_ylim(0, 5.1)

    # Panel B: Real Shetaya 9-soil LOO Kinetic RMSE
    ax = axes[0, 1]
    s_methods = list(ts.keys())
    x2 = np.arange(len(s_methods))
    i_m = [ts[m]["iodide_rmse"][0] for m in s_methods]
    i_s = [ts[m]["iodide_rmse"][1] for m in s_methods]
    io3_m = [ts[m]["iodate_rmse"][0] for m in s_methods]
    io3_s = [ts[m]["iodate_rmse"][1] for m in s_methods]
    ax.bar(x2 - w / 2, i_m, yerr=i_s, capsize=3.5, width=w,
           color=["#0F766E" if m == "IodoMORPH" else "#3B82F6" for m in s_methods],
           edgecolor="#1E293B", label=r"$I^-$ RMSE ($\pm$ std across 9 soils)")
    ax.bar(x2 + w / 2, io3_m, yerr=io3_s, capsize=3.5, width=w,
           color=["#F59E0B" if m == "IodoMORPH" else "#93C5FD" for m in s_methods],
           edgecolor="#1E293B", label=r"$IO_3^-$ RMSE ($\pm$ std across 9 soils)")
    ax.set_xticks(x2)
    ax.set_xticklabels(s_methods, rotation=24, ha="right", fontsize=8.5)
    ax.set_ylabel(r"Kinetic RMSE ($\mu$g kg$^{-1}$)  [lower is better]")
    ax.set_title("B. Real Shetaya 9-Soil LOO Kinetics (Table V)\nIodoMORPH Cuts I- Cross-Soil Std 13x vs. FNO")
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax.grid(axis="y", ls=":", alpha=0.6)
    ax.set_ylim(0, 138)
    ax.annotate("48.2 ± 3.5\n(13x tighter std)", xy=(5 - w / 2, 53), xytext=(3.85, 114),
                arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.4),
                fontsize=8.0, fontweight="bold", color="#0F766E",
                bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#0F766E"))

    # Panel C: Synthetic OOD Geochemical Shift
    ax = axes[1, 0]
    org_m = [ts[m]["ood_organic_mae"][0] for m in s_methods]
    org_s = [ts[m]["ood_organic_mae"][1] for m in s_methods]
    acd_m = [ts[m]["ood_acidic_mae"][0] for m in s_methods]
    acd_s = [ts[m]["ood_acidic_mae"][1] for m in s_methods]
    ax.bar(x2 - w / 2, org_m, yerr=org_s, capsize=3.5, width=w,
           color=["#0F766E" if m == "IodoMORPH" else "#64748B" for m in s_methods],
           edgecolor="#1E293B", label="OOD-Organic MAE (5 seeds)")
    ax.bar(x2 + w / 2, acd_m, yerr=acd_s, capsize=3.5, width=w,
           color=["#D97706" if m == "IodoMORPH" else "#CBD5E1" for m in s_methods],
           edgecolor="#1E293B", label="OOD-Acidic MAE (5 seeds)")
    ax.set_xticks(x2)
    ax.set_xticklabels(s_methods, rotation=24, ha="right", fontsize=8.5)
    ax.set_ylabel("OOD MAE  [lower is better]")
    ax.set_title("C. Out-of-Distribution Geochemical Transfer (Table V, Synthetic)")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)
    ax.grid(axis="y", ls=":", alpha=0.6)
    ax.set_ylim(0, 4.35)
    ax.annotate("Best overall\nOOD-acidic (1.49)", xy=(5 + w / 2, 1.78), xytext=(3.65, 2.75),
                arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.4),
                fontsize=8.0, fontweight="bold", color="#B45309",
                bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#D97706"))

    # Panel D: 100-y Zero-Forcing Drift (%) & Koopman tau error
    ax = axes[1, 1]
    i_methods = list(ti.keys())
    x3 = np.arange(len(i_methods))
    drifts = [ti[m]["drift_100y_pct"][0] for m in i_methods]
    d_stds = [ti[m]["drift_100y_pct"][1] for m in i_methods]
    bar_cols = ["#0F766E" if m in ("IodoMORPH", "Mechanistic FV") else "#DC2626" for m in i_methods]
    bars = ax.bar(x3, drifts, yerr=d_stds, capsize=3.5, color=bar_cols, edgecolor="#1E293B", width=0.58)
    ax.set_xticks(x3)
    ax.set_xticklabels(i_methods, rotation=24, ha="right", fontsize=8.5)
    ax.set_ylabel("100-y Zero-Forcing Drift (%)  [lower is better]")
    ax.set_title("D. 100-Year Conservation & Slow-Mode Recovery (Table VI, Synthetic)")
    ax.grid(axis="y", ls=":", alpha=0.6)
    ax.set_ylim(0, 51)
    for bar, m, val in zip(bars, i_methods, drifts):
        tau = ti[m]["tau_error_pct"][0]
        tau_lbl = ">250%" if tau >= 249.9 else f"{tau:.1f}%"
        ax.text(bar.get_x() + bar.get_width() / 2, val + d_stds[i_methods.index(m)] + 1.2,
                f"{val:.2f}%\n(tau:{tau_lbl})", ha="center", va="bottom", fontsize=7.3,
                fontweight="bold" if m == "IodoMORPH" else "normal",
                color="#0F766E" if m == "IodoMORPH" else "#1E293B")

    fig.suptitle("IodoMORPH Benchmark Results Across Real Open-Access & Explicitly Synthetic Suites", fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(ASSETS / "benchmark_comparison.png", bbox_inches="tight")
    plt.close(fig)


def make_ablation_and_robustness() -> None:
    tab = FROZEN["table_ablation"]
    tr = FROZEN["table_robust"]
    sk = FROZEN["sensitivity_K"]

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 5.0))

    # Panel A: Table VII Ablations
    ax = axes[0]
    pretty = {
        "full": "Full IodoMORPH",
        "deterministic_assimilation": "Deterministic assim.",
        "no_volatilization_gateway": "- Volatilization gate",
        "no_directional_attention": "- Directional attn.",
        "fixed_operator": "Fixed operator",
        "no_isotope_sharing": "- Isotope sharing",
        "no_species_switching": "- Species switching",
        "no_koopman": "- Koopman memory",
        "no_conservative_projection": "- Conserv. projection",
    }
    keys = list(pretty.keys())
    y = np.arange(len(keys))
    vals = [tab[k]["spatial_nmae"] for k in keys]
    cols = ["#0F766E" if k == "full" else ("#DC2626" if k == "no_conservative_projection" else "#64748B") for k in keys]
    bars = ax.barh(y, vals, color=cols, edgecolor="#1E293B", height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels([pretty[k] for k in keys], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlabel("Real UKTS Spatial nMAE  [lower is better]")
    ax.set_title("A. Ablation Study (Table VII)")
    ax.set_xlim(0.28, 0.535)
    ax.grid(axis="x", ls=":", alpha=0.6)
    for bar, k in zip(bars, keys):
        note = f"{tab[k]['spatial_nmae']:.3f}"
        if k == "no_conservative_projection":
            note += " (Drift 18.5%!)"
        elif k == "no_species_switching":
            note += " (+71% JSD)"
        elif k == "deterministic_assimilation":
            note += " (2x PCI)"
        elif k == "full":
            note += " (Best)"
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2, note,
                va="center", ha="left", fontsize=7.5,
                fontweight="bold" if k in ("full", "no_conservative_projection") else "normal",
                color="#DC2626" if k == "no_conservative_projection" else ("#0F766E" if k == "full" else "#1E293B"))

    # Panel B: Table VIII Robustness & Resolution Transfer
    ax = axes[1]
    conds = ["full_info", "thin_75", "thin_50", "thin_25", "no_speciation", "coarser_2x", "finer_2x"]
    clbls = ["Full\n100%", "Thin\n75%", "Thin\n50%", "Thin\n25%", "No\nSpec.", "2x Coarse\n(Real)", "2x Fine\n(Syn.)"]
    x = np.arange(len(conds))
    rmae = [tr[c]["rel_mae"] for c in conds]
    picp = [tr[c]["picp_95"] for c in conds]

    l1 = ax.plot(x, rmae, "o-", color="#0F766E", lw=2.2, markersize=6.5, label="Rel. MAE (left)")
    ax.axhline(1.0, color="#94A3B8", ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(clbls, fontsize=7.6)
    ax.set_ylabel("Relative MAE  [1.0 = full info]", color="#0F766E", fontweight="bold")
    ax.set_ylim(0.88, 1.38)
    ax.grid(axis="y", ls=":", alpha=0.6)
    ax.set_title("B. Robustness & Resolution Transfer (Table VIII)")

    ax2 = ax.twinx()
    l2 = ax2.plot(x, picp, "s--", color="#D97706", lw=1.9, markersize=5.8, label="PICP_95 % (right)")
    ax2.axhline(95.0, color="#F59E0B", ls=":", lw=1.0)
    ax2.set_ylabel("PICP$_{95}$ Coverage (%)", color="#B45309", fontweight="bold")
    ax2.set_ylim(68, 105)

    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=7.8, frameon=True)

    # Panel C: Regime-count sensitivity sweep
    ax = axes[2]
    ks = [2, 3, 5, 7, 9]
    k_nmae = [sk[f"K={k}"]["spatial_nmae"] for k in ks]
    k_jsd = [sk[f"K={k}"]["jsd"] for k in ks]
    l3 = ax.plot(ks, k_nmae, "o-", color="#1D4ED8", lw=2.2, markersize=6.5, label="UKTS Spatial nMAE (left)")
    ax.set_xticks(ks)
    ax.set_xlabel("Number of Geochemical Regimes K")
    ax.set_ylabel("Spatial nMAE", color="#1D4ED8", fontweight="bold")
    ax.set_ylim(0.22, 0.44)
    ax.grid(axis="y", ls=":", alpha=0.6)
    ax.set_title("C. Sensitivity to Regime Count K\n(0.000% Zero-Forcing Drift for All K)")

    ax3 = ax.twinx()
    l4 = ax3.plot(ks, k_jsd, "^--", color="#0F766E", lw=2.0, markersize=6.5, label="Speciation JSD (right)")
    ax3.set_ylabel("Speciation JSD", color="#0F766E", fontweight="bold")
    ax3.set_ylim(0.010, 0.020)
    ax3.annotate("Default K=5\n(JSD 0.0134)", xy=(5, sk["K=5"]["jsd"]), xytext=(5.5, 0.0112),
                 arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.3),
                 fontsize=7.8, fontweight="bold", color="#0F766E")

    lines2 = l3 + l4
    ax.legend(lines2, [l.get_label() for l in lines2], loc="upper right", fontsize=7.8, frameon=True)

    fig.suptitle("IodoMORPH Ablations, Stress-Test Robustness & Hyperparameter Stability", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(ASSETS / "ablation_and_robustness.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_architecture_diagram()
    make_ukts_map()
    make_benchmark_comparison()
    make_ablation_and_robustness()
    for p in sorted(ASSETS.glob("*.png")):
        print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
