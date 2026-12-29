# IodoMORPH Technical Tutorial

This tutorial walks through the physics, architecture, diagnostics, and Python API of **IodoMORPH** step by step.

![IodoMORPH Architecture](assets/iodomorph_architecture.png)

---

## 1. Understanding the Forest Iodine Field Representation

Every training or inference sample is encoded in an [`EcosystemFieldSample`](../src/iodomorph/data/schema.py) containing:

- **`state_t`**: 5-species iodine field of shape `(5, Nz, H, W)`:
  - Channel `0`: Iodide ($\mathrm{I^-}$) — mobile inorganic anion
  - Channel `1`: Iodate ($\mathrm{IO_3^-}$) — oxic inorganic anion, strongly sorbed by Fe/Al oxides
  - Channel `2`: Labile organic iodine ($\mathrm{I_{orgL}}$) — fast microbial/humic cycling pool
  - Channel `3`: Stabilized organic iodine ($\mathrm{I_{orgS}}$) — decadal-to-centennial soil storage
  - Channel `4`: Volatile precursor pool ($\mathrm{I_{vol}}$) — methylated/volatile iodine ($\mathrm{CH_3I}, \mathrm{I_2}$)
- **`forcing`**: 13-channel environmental tensor of shape `(13, Nz, H, W)`:
  `[T, theta_w, pH, Eh, SOC, DOC, Fe, Al, P, Q, D_wet, D_dry, VPD]`
- **`forcing_mask`**: Binary mask of shape `(13, Nz, H, W)` indicating which forcings are actually observed (missing variables are never imputed with fake zeros).
- **`volumes`**: Finite-volume cell volumes $V_j$ of shape `(Nz, H, W)` used for exact inventory accounting.
- **`dt_days`**: Forecast time horizon $\Delta t$ (e.g., `1.0` day, `30.0` days, `3652.5` days for 10 years, or `36525.0` days for 100 years).

---

## 2. Verifying Exact Mass Conservation in the 3D FV Simulator

Before training neural operators, you can inspect the mass-conserving mechanistic reference simulator [`MechanisticFVSimulator`](../src/iodomorph/physics/simulator.py):

```python
import numpy as np
import torch
from iodomorph.physics.simulator import MechanisticFVSimulator, SimulatorParams
from iodomorph.physics.projection import compute_inventory

sim = MechanisticFVSimulator(SimulatorParams())
state_0 = torch.full((1, 5, 4, 8, 8), 1.0)
forcing = torch.zeros((1, 13, 4, 8, 8))
forcing[:, 0] = 10.0   # Temperature (deg C)
forcing[:, 1] = 0.30   # Soil moisture theta_w
forcing[:, 2] = 5.2    # Soil pH
forcing[:, 4] = 4.5    # SOC (%)
volumes = torch.ones((1, 4, 8, 8))

# Zero-net-forcing rollout over 100 years (36,525 days)
out = sim.step(state_0, forcing, volumes, dt_days=36525.0, zero_net_forcing=True)
b0 = compute_inventory(state_0, volumes).item()
b1 = compute_inventory(out["state_next"], volumes).item()

print(f"Initial inventory: {b0:.6f}")
print(f"100-y inventory:   {b1:.6f}")
print(f"Relative drift:    {100.0 * abs(b1 - b0) / b0:.8f}%")
```

Because vertical advection, diffusion, litterfall, and root uptake are applied sequentially with positivity-preserving flux limiters, `MechanisticFVSimulator` guarantees non-negativity and exact conservation even at $\Delta t = 10^6\text{ yr}$.

---

## 3. Differentiable Weighted Water-Filling Projection & PCI Audit

IodoMORPH's final layer ([`conservative_projection`](../src/iodomorph/physics/projection.py)) projects any unconstrained neural proposal $\tilde{\mathbf{X}}$ onto the feasible conservative simplex:

$$\mathbf{X}^* = \arg\min_{\mathbf{X} \ge 0,\; \mathbf{a}^\top \mathbf{X} = B_{\text{target}}} \sum_j w_j \|\mathbf{X}_j - \tilde{\mathbf{X}}_j\|_2^2$$

- Cells with **high observation confidence** ($a_0 \approx 1$) receive larger weights $w_j$ so unobserved cells absorb conservation repairs rather than distorting directly measured pixels.
- The **Projection-Correction Index (PCI)** measures how heavily the projection had to repair the neural proposal:
  $$\mathrm{PCI} = \frac{\|\mathbf{X}^* - \tilde{\mathbf{X}}\|_1}{\|\mathbf{X}^*\|_1 + \epsilon}$$
- **How to interpret PCI in practice:**
  - Low PCI (`< 10%`, as seen on UKTS real folds at `9.1%` and thinning tests at `4.8%`) confirms the learned neural dynamics align closely with ecosystem mass balance.
  - High PCI (`79.3%` in unsupervised 100-y synthetic rollouts) warns you that boundary volatilization/leaching fluxes are poorly constrained at that horizon—even though the projected state remains numerically conservative.

```python
import torch
from iodomorph.physics.projection import conservative_projection, compute_pci

x_tilde = torch.rand(2, 5, 4, 8, 8, requires_grad=True)
volumes = torch.ones(2, 4, 8, 8)
weights = torch.ones(2, 5, 4, 8, 8)
b_target = torch.tensor([300.0, 320.0])

x_star = conservative_projection(x_tilde, volumes, b_target, weights)
pci = compute_pci(x_tilde, x_star)

# Exact analytical IFT gradient flows cleanly through the projection
loss = (x_star ** 2).sum()
loss.backward()
print("Projected inventories:", (x_star.sum(dim=1) * volumes).sum(dim=(1, 2, 3)).tolist())
print("PCI (%):", (100.0 * pci).tolist())
```

---

## 4. Training IodoMORPH & Inspecting Learned Regimes & Koopman $\tau_j$

```python
import torch
from iodomorph import IodoMORPH, IodoMORPHConfig, TrainConfig, IodoMORPHTrainer
from iodomorph.data.synthetic import build_synthetic_suite
from iodomorph.training.trainer import forward_sample_iodomorph

suite = build_synthetic_suite(seed=13, nz=4, height=8, width=8, n_train=8, n_val=2, n_test=2)
model = IodoMORPH(IodoMORPHConfig.compact())
trainer = IodoMORPHTrainer(TrainConfig(pretrain_epochs=2, max_epochs=8, warmup_epochs=1))
trainer.fit(model, suite.train_rasters, suite.val_rasters, seed=13)

model.eval()
with torch.no_grad():
    out = forward_sample_iodomorph(model, suite.test_rasters[0], device=torch.device("cpu"), n_samples=16)

# 1. Geochemical regime probabilities rho_k (B, K=5, Nz, H, W)
mean_regime_usage = out.regime_map.mean(dim=(0, 2, 3, 4)).tolist()
print("Mean regime weights across K=5 regimes:", [round(r, 3) for r in mean_regime_usage])

# 2. Recoverable slow-storage Koopman time scales (days)
taus = out.koopman_tau_days.cpu().numpy()
print("Slowest Koopman mode (years):", float(taus[taus < 1e7].max() / 365.25))

# 3. Dual-isotope 129I/127I posterior ratio (if state_t_129 is provided)
if out.isotope_output is not None:
    print("Predicted 129I/127I ratio:", float(out.isotope_output["ratio_mean"].item()))
```

---

## 5. Comparing Against All 10 Baselines & Statistical Testing

```python
import numpy as np
from iodomorph.baselines.factory import BASELINE_NAMES, build_baseline
from iodomorph.evaluation.statistics import wilcoxon_holm_compare

print("Available baselines:", BASELINE_NAMES)
fno = build_baseline("fno", compact=True)
pino = build_baseline("pino", compact=True)

# Paired Wilcoxon signed-rank + Holm-Bonferroni + 10,000-rep block-bootstrap 95% CI
comparisons = wilcoxon_holm_compare(
    iodomorph_scores=np.array([2.63, 2.81, 3.12, 1.51, 3.68]),
    baseline_scores={
        "FNO": np.array([3.27, 2.78, 3.10, 1.51, 2.85]),
        "Mechanistic FV": np.array([3.09, 3.66, 3.60, 2.41, 5.07]),
    },
    metric_name="ukts_mae",
    n_bootstrap=10000,
    block_length=2,
)
for c in comparisons:
    print(f"vs {c.baseline_name:15s}: diff={c.mean_diff:+.2f}, 95% CI=[{c.ci_low:+.2f}, {c.ci_high:+.2f}], Holm p={c.holm_p:.3f}")
```

---

## 6. Adapting IodoMORPH to Your Own GeoTIFF Raster or Site Profiles

1. **Spatial GeoTIFF Grids:** Use [`load_ukts_geotiff`](../src/iodomorph/data/loaders.py) together with [`spatial_block_split`](../src/iodomorph/data/splits.py) (`buffer_cells >= 2`) and [`TrainOnlyScaler`](../src/iodomorph/data/splits.py) so normalization statistics never leak from held-out geographic blocks.
2. **Forest Depth Profiles:** Pack your site measurements into `EcosystemFieldSample` with vertical coordinates `z_coords` and thicknesses `dz`, keeping all horizons of each forest site inside the same fold via [`group_kfold_split`](../src/iodomorph/data/splits.py).
3. **Static Equilibrium vs. Dynamic Rollouts:** For single-time-snapshot regional topsoil rasters (such as UKTS), set `static_equilibrium=True` in `model.forward(...)` so the model predicts spatial equilibrium budgets from covariates without requiring a previous-timestep iodine field.
