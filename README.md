# IodoMORPH

**Regime-Adaptive Neural Operator Digital Twin for Multiscale Iodine Modelling in Forest Ecosystems**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-36%2F36%20passing-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Forest 4.0](https://img.shields.io/badge/Horizon%20Europe-Forest%204.0%20(101059985)-0F766E.svg)](#acknowledgments--citation)

Official PyTorch implementation, leakage-controlled real + synthetic benchmark suite, frozen experimental results, and reproducibility toolkit for:

> **Regime-Adaptive Neural Operator Digital Twin for Multiscale Iodine Modelling in Forest Ecosystems**  
> Robertas Damaševičius & Rytis Maskeliūnas  
> *Centre of Excellence in Smart Forestry "Forest 4.0" (Horizon Europe Grant No. 101059985)*

---

## Table of Contents

1. [Overview & Scientific Motivation](#1-overview--scientific-motivation)
2. [Proposed Method & Architecture Visual](#2-proposed-method--architecture-visual)
3. [Open-Access Datasets & Leakage Controls](#3-open-access-datasets--leakage-controls)
4. [Installation](#4-installation)
5. [Quickstart Tutorial (CLI & Python API)](#5-quickstart-tutorial-cli--python-api)
6. [Key Benchmark & Ablation Results](#6-key-benchmark--ablation-results)
7. [Reproducing the Paper & Manuscript Tables](#7-reproducing-the-paper--manuscript-tables)
8. [Repository Structure](#8-repository-structure)
9. [Pushing to Your GitHub Repository](#9-pushing-to-your-github-repository)
10. [Acknowledgments, Data Licenses & Citation](#10-acknowledgments-data-licenses--citation)

---

## 1. Overview & Scientific Motivation

Iodine cycling in forest ecosystems spans sharply separated physical scales: rapid redox speciation ($\mathrm{I^-} \leftrightarrow \mathrm{IO_3^-} \leftrightarrow \mathrm{I_{org}}$) and wet-pulse infiltration occur over hours to days, whereas stabilized organic soil iodine and radioiodine ($^{129}\mathrm{I}$, $t_{1/2} \approx 1.57 \times 10^7\text{ yr}$) persist for decades to centuries, with soil holding roughly **99.9%** of ecosystem iodine stocks.

- **Classical compartment models** conserve mass and offer mechanistic hypotheses, but fix topology and kinetic rate laws before data are seen.
- **Conventional deep sequence models** (RNNs, Transformers) fit irregular points, but lack spatial resolution transfer, geochemical regime adaptation, speciation structure, and mass conservation.
- **IodoMORPH** learns a conditional, resolution-transferable **ecosystem solution operator** over a 5-species 3D forest iodine field while generating calibrated posterior ensembles via conditional flow matching and enforcing exact non-negativity and ecosystem-scale mass closure through a differentiable finite-volume projection.

---

## 2. Proposed Method & Architecture Visual

![IodoMORPH 10-Stage Architecture Diagram](docs/assets/iodomorph_architecture.png)

### Continuous State, Forcing & Mass Budget

IodoMORPH represents ecosystem iodine over horizontal forest space $\Omega \subset \mathbb{R}^2$ and vertical canopy/soil depth $z \in [0, z_{\max}]$ as a five-species non-negative field:

$$\mathbf{X}(\mathbf{r}, z, t) = \left[X_{\mathrm{I^-}},\; X_{\mathrm{IO_3^-}},\; X_{\mathrm{orgL}},\; X_{\mathrm{orgS}},\; X_{\mathrm{vol}}\right]^\top \in \mathbb{R}_+^5$$

driven by 13 environmental forcings $\mathbf{u} = [T, \theta_w, \mathrm{pH}, E_h, \mathrm{SOC}, \mathrm{DOC}, \mathrm{Fe}, \mathrm{Al}, P, Q, D_{\text{wet}}, D_{\text{dry}}, \mathrm{VPD}]$ with explicit missingness masks. For isotope $a \in \{127, 129\}$ and cell volumes $V_j$, total inventory $B_t^{(a)} = \sum_j V_j \sum_s X_{j,s,t}^{(a)}$ satisfies:

$$B_{t+\Delta t}^{(a)} = B_t^{(a)} + D_t^{(a)} + W_t^{(a)} - L_t^{(a)} - V_t^{(a)} - E_t^{(a)} - \delta_{a,129}\left(1 - e^{-\lambda_{129}\Delta t}\right) B_t^{(129)}$$

### End-to-End Algorithm 1 Data Flow

```mermaid
flowchart LR
    A["Sparse Field Data & 13 Forcings"] --> B["Multi-Res Evidence Encoder\n(Local H_0, Land H_L, Info a_0)"]
    B --> C["Flow-Matching Assimilator\n(M Posterior Particles)"]
    B --> D["Redox-Organic Router\n(K=5 Soft Weights rho_k)"]
    C --> E["Morphing Spectral FNO\n(Local + Landscape + Cross-Attn)"]
    D -.-> E
    E --> F["Koopman Slow Memory\n(exp(A dt), tau_j)"]
    F --> G["Directional Hydro Attention\n(3D 7-Neighbor Stencil)"]
    G --> H["Species Switching & Volatilization\n(5x5 Transition + Boundary Gates)"]
    H --> I["Dual-Isotope Operator\n(127I / 129I + Analytical Decay)"]
    I --> J["Differentiable FV Projection\n(Water-Filling + PCI / MCE Audit)"]
    J --> K["Support-Aware Decoders\n(Rasters, Profiles, Speciation, BDL)"]
```

### Core Architectural Modules

| # | Module | Implementation | Role in the Digital Twin |
|---:|---|---|---|
| 1 | **Multi-Resolution Evidence Encoder** | [`src/iodomorph/models/encoder.py`](src/iodomorph/models/encoder.py) | Fourier $(x,y)$, log-depth $z$, seasonal/elapsed-time encodings, density-normalized point splatting, and cross-scale FiLM modulation. |
| 2 | **Redox–Organic Regime Router** | [`src/iodomorph/models/router.py`](src/iodomorph/models/router.py) | Unsupervised $K=5$ soft regime weights $\rho_k$ with anti-collapse entropy and 3D total-variation smoothness regularization. |
| 3 | **Conditional Flow-Matching Assimilator** | [`src/iodomorph/models/flow_matching.py`](src/iodomorph/models/flow_matching.py) | Residual optimal-transport conditional flow integrated via Heun ODE steps to sample $M$ posterior latent field particles. |
| 4 | **Coupled Morphing Spectral FNO** | [`src/iodomorph/models/spectral_operator.py`](src/iodomorph/models/spectral_operator.py) | Vectorized $K$-regime mixture of Fourier kernels $R_{\text{eff}}(k) = \sum_k \rho_k R^{(k)}(k)$ across local + landscape grids with geographic cross-attention. |
| 5 | **Koopman Slow-Memory Channel** | [`src/iodomorph/models/koopman.py`](src/iodomorph/models/koopman.py) | Low-pass latent projection evolved via $\exp(\mathbf{A}\Delta t)$ with stability penalty $\Re(\lambda_j) < 0$ and diagnostic storage time scales $\tau_j = -1/\Re(\lambda_j)$. |
| 6 | **Directional Hydrological Attention** | [`src/iodomorph/models/hydro_attention.py`](src/iodomorph/models/hydro_attention.py) | Anisotropic 3D 7-neighbor stencil encoding downward infiltration, lateral subsurface flow, and upward root uptake. |
| 7 | **Species-Switching & Volatilization** | [`src/iodomorph/models/species_switching.py`](src/iodomorph/models/species_switching.py), [`volatilization.py`](src/iodomorph/models/volatilization.py) | Context-dependent $5 \times 5$ Markov species transitions and explicit atmosphere–canopy–soil volatilization/leaching gates. |
| 8 | **Dual-Isotope Shared Operator** | [`src/iodomorph/models/dual_isotope.py`](src/iodomorph/models/dual_isotope.py) | Shared dynamics with rank-8 isotope adapters, analytical $^{129}\mathrm{I}$ decay, and FP32 ratio head (zero $^{129}\mathrm{I} \to {}^{127}\mathrm{I}$ leakage). |
| 9 | **Differentiable FV Projection + PCI Audit** | [`src/iodomorph/physics/projection.py`](src/iodomorph/physics/projection.py) | Exact $O(N\log N)$ FP32/FP64 weighted water-filling onto $\{\mathbf{X}\ge 0,\; \mathbf{a}^\top \mathbf{X} = B_{\text{target}}\}$ with exact IFT backward pass (verified via `gradcheck`). Audits repair magnitude via $\mathrm{PCI} = \|\mathbf{X}^* - \tilde{\mathbf{X}}\|_1 / (\|\mathbf{X}^*\|_1 + \epsilon)$. |
| 10 | **Support-Aware Probabilistic Decoders** | [`src/iodomorph/models/decoders.py`](src/iodomorph/models/decoders.py) | Topsoil raster, depth-integral, and speciation decoders with log-Student-$t$, LogNormal, and left-censored BDL likelihoods. |

For an in-depth walkthrough with equations and code recipes, see **[`docs/TUTORIAL.md`](docs/TUTORIAL.md)**.

---

## 3. Open-Access Datasets & Leakage Controls

![Real BGS UKTS Topsoil Iodine Field and 5-Fold Spatial Blocks](docs/assets/ukts_real_iodine_map.png)

Our benchmark strictly separates **real open-access observations** from **explicitly synthetic mechanistic stress tests**:

| Task | Source | Evidence Tier | Size & Support | Leakage Control |
|---|---|---|---|---|
| **T1** | [BGS UKTS 500-m GeoTIFFs](https://doi.org/10.5285/76b69adf-699b-4032-a751-2db0991d55f6) | Open gridded observation | 12 co-registered element rasters, **672,267 valid UK pixels** (120 $8\times 8$ tiles) | 5 contiguous geographic blocks with $\ge 4\text{ km}$ buffer strips; train-only scaling |
| **T2** | [BGS CR/03/004N](https://nora.nerc.ac.uk/id/eprint/10725/) | Open literature database | **1,736 soil records** across **94 publications** | 5-fold strict publication grouping |
| **T3a** | [Roulier et al. (2019)](https://hal-univ-pau.archives-ouvertes.fr/hal-02095001v1) | Published field benchmark | **48 French RENECOFOR forest sites** $\times$ 3 compartments + 18 covariates | 5-fold complete site holdout |
| **T3b** | [Shetaya et al. (2012)](https://nora.nerc.ac.uk/id/eprint/16640/) | Published controlled incubation | **9 UK soils** $\times$ 2 temperatures ($10^\circ\mathrm{C}, 20^\circ\mathrm{C}$), 180 kinetic points | 9-fold leave-one-soil-out (full time course held together) |
| **T4 / T5** | `MechanisticFVSimulator` | **Explicitly synthetic** | 3D 5-species + $^{129}\mathrm{I}/^{127}\mathrm{I}$ trajectories across 5 primary seeds | Held-out acidic & organic regimes; free-running 10-y & 100-y horizons |

> **Note:** Extracted processed CSVs for T2/T3a/T3b are included in `data_real/processed/`. Raw 119 MB BGS GeoTIFFs and third-party PDFs are excluded from Git via `.gitignore` and can be downloaded automatically with `python scripts/prepare_real_datasets.py`.

---

## 4. Installation

### Prerequisites
- Python **3.11** or **3.12**
- Linux, macOS, or Windows (CPU or CUDA GPU)

### Option A: Standard `pip` + `venv`

```bash
git clone https://github.com/<your-username>/iodomorph.git
cd iodomorph

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Core package + geospatial rasterio + pytest dev tools
pip install --upgrade pip
pip install -e ".[geo,dev]"
```

### Option B: Fast Setup with `uv`

```bash
git clone https://github.com/<your-username>/iodomorph.git
cd iodomorph

uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[geo,dev]" matplotlib pypdf pdfplumber
```

### Verify Your Installation (36 Unit & Physics Tests)

```bash
pytest -v
```

This verifies:
- Exact $O(N\log N)$ weighted water-filling projection + finite-difference `gradcheck` (`tests/test_projection.py`)
- Unconditionally positive, exact-conservation 3D FV simulator up to $10^6\text{ yr}$ (`tests/test_simulator.py`)
- Full Algorithm 1 forward/backward pass, dual-isotope non-leakage, and all 8 ablations (`tests/test_modules.py`)
- All 10 Table I baselines (`tests/test_baselines.py`)
- Spatial-block buffer leakage controls & `TrainOnlyScaler` (`tests/test_data_and_splits.py`)
- Metrics, Wilcoxon–Holm statistics, and end-to-end training (`tests/test_metrics_and_end_to_end.py`)

---

## 5. Quickstart Tutorial (CLI & Python API)

### A. Command-Line Interface (`iodomorph`)

```bash
# 1. Inspect available commands
iodomorph --help

# 2. Run a fast synthetic end-to-end demo comparing IodoMORPH vs baselines
iodomorph demo --seed 13 --epochs 6 --out results_synthetic_demo.json

# 3. Run all 9 Table VII ablation variants on a compact synthetic suite
iodomorph ablate --seed 13 --epochs 5 --out results_ablations.json

# 4. Run all 9 Table VIII robustness & resolution-transfer stress tests
iodomorph robust --seed 13 --epochs 5 --out results_robustness.json

# 5. Run Section VI.E sensitivity sweep over geochemical regime count K
iodomorph sensitivity --seed 13 --epochs 4 --out results_sensitivity.json
```

### B. Python API — Build, Train, Forecast & Audit PCI

```python
import torch
from iodomorph import IodoMORPH, IodoMORPHConfig, TrainConfig, IodoMORPHTrainer
from iodomorph.data.synthetic import build_synthetic_suite
from iodomorph.training.trainer import forward_sample_iodomorph

# 1. Instantiate full Table II model (7,551,556 params) OR compact CPU model
full_model = IodoMORPH(IodoMORPHConfig())               # 7.55M params (GPU recommended)
model = IodoMORPH(IodoMORPHConfig.compact())            # Compact width (fast on CPU)

# 2. Generate a leakage-controlled synthetic ecosystem suite
suite = build_synthetic_suite(seed=13, nz=4, height=8, width=8, n_train=6, n_val=2, n_test=2)

# 3. Two-stage training (synthetic pretraining + multi-source fine-tuning)
trainer = IodoMORPHTrainer(TrainConfig(pretrain_epochs=2, max_epochs=5, warmup_epochs=1))
history = trainer.fit(
    model,
    train_rasters=suite.train_rasters,
    val_samples=suite.val_rasters,
    site_samples=suite.site_records,
    process_samples=suite.process_profiles,
    pretrain_samples=suite.train_rasters[:4],
    seed=13,
)

# 4. Posterior ensemble inference + dual-isotope & conservation audit
model.eval()
with torch.no_grad():
    out = forward_sample_iodomorph(model, suite.test_rasters[0], device=torch.device("cpu"), n_samples=16)

print("Posterior state shape (M, B, S, Nz, H, W):", tuple(out.state_particles.shape))
print("Pre-projection MCE (%):", float(out.mce.mean()))
print("Projection-Correction Index PCI (%):", float(out.pci.mean()))
print("Koopman spectral radius:", float(out.koopman_spectral_radius))
print("Regime map shape (B, K, Nz, H, W):", tuple(out.regime_map.shape))
```

### C. Running Any Ablation Variant in 1 Line

```python
cfg = IodoMORPHConfig.compact()
no_proj_model = IodoMORPH(cfg.as_ablation("no_conservative_projection"))
fixed_fno_model = IodoMORPH(cfg.as_ablation("fixed_operator"))
det_assim_model = IodoMORPH(cfg.as_ablation("deterministic_assimilation"))
```

Supported ablation keys: `"full"`, `"fixed_operator"`, `"no_koopman"`, `"no_directional_attention"`, `"no_species_switching"`, `"deterministic_assimilation"`, `"no_isotope_sharing"`, `"no_volatilization_gateway"`, `"no_conservative_projection"`.

---

## 6. Key Benchmark & Ablation Results

![IodoMORPH Benchmark Comparison Across Real and Synthetic Suites](docs/assets/benchmark_comparison.png)

![IodoMORPH Ablations, Stress-Test Robustness, and K-Sensitivity](docs/assets/ablation_and_robustness.png)

### Headline Takeaways (from [`results/frozen_study_results.json`](results/frozen_study_results.json))

- **Real Cross-Soil Kinetics (Shetaya 2012, 9 LOO UK soils):** IodoMORPH attains `48.2 ± 3.5 µg/kg` for $\mathrm{I^-}$ (**13× lower cross-soil standard deviation** than FNO at `70.5 ± 45.5`, and significantly better than Mechanistic FV at `103.9 ± 18.7`, Holm $p = 0.020$, $d = -3.57$) and second-best $\mathrm{IO_3^-}$ RMSE (`32.5 ± 6.8`).
- **Out-of-Distribution Geochemical Transfer (Synthetic, 5 seeds):** IodoMORPH achieves the **lowest overall OOD-acidic MAE** (`1.49 ± 0.22`, outperforming FNO `2.84`, PINO `1.71`, and perturbed Mechanistic FV `1.79`), lowest neural OOD-organic MAE (`1.44 ± 0.41`), and lowest neural speciation divergence (`JSD = 0.025 ± 0.008`).
- **Century-Scale Conservation & Slow Memory (Synthetic, 5 seeds):** Exact `0.000%` 100-y zero-forcing drift (vs. `9.4%–35.5%` for unconstrained neural baselines) and lowest neural slow-mode time-scale error (`tau` error `64.2%` vs. `91.9%` for KNO and `>250%` for non-Koopman models), with `95%` directional consistency under $^{129}\mathrm{I}$ deposition shifts.
- **Honest Empirical Boundaries & PCI Audit:** Gradient-boosted trees remain strongest on static UKTS mapping (`2.32` vs. `2.75 mg/kg` for compact IodoMORPH, though neural operators edge out XGBoost on cross-publication BGS soil transfer: `3.68–3.69` vs. `3.74`), and compact single-kernel FNO (`1.51 mg/kg`) outperforms multi-module IodoMORPH (`1.89`) on the small 48-site Roulier profile cohort. Crucially, during unsupervised 100-y free-running extrapolation, elevated state error (`nMAE 2.99`) is immediately flagged by high `PCI = 79.31%`, validating conservation as a transparent physical audit.
- **Ablations & Stress Tests:** Full IodoMORPH achieves the best UKTS spatial nMAE (`0.341`) and CRPS (`2.300`) across all nine ablations; removing conservative projection spikes 100-y drift to `18.523%`; 75% thinning degrades Rel. MAE smoothly to `1.256` with `88.0%` coverage; and 2× real UKTS coarsening (500 m → 1 km) runs **10.8× faster** (`11.6` vs. `125.8 ms/tile`) at `Rel. MAE = 1.075`.

---

## 7. Reproducing the Paper & Manuscript Tables

All study experiments are modular, checkpointed per fold/variant, and mapped 1-to-1 to the manuscript tables (see **[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)** for full details):

```bash
# 1. Download open-access BGS UKTS GeoTIFFs & published papers and extract CSVs
python scripts/prepare_real_datasets.py

# 2. Run real open-access benchmarks (Table IV + real Table V columns)
python scripts/run_a1_ukts.py
python scripts/run_a2_bgs_roulier_shetaya.py

# 3. Run explicitly synthetic process & dual-isotope benchmarks (Tables V & VI)
python scripts/exp_t4_t5_process.py

# 4. Run Table VII ablations & Table VIII robustness + K-sensitivity sweeps
python scripts/run_c1_ablations.py --max-new 9 --folds 2
python scripts/run_c2_robustness_sensitivity.py

# 5. Freeze results, run Wilcoxon-Holm + 10,000-rep block-bootstrap CIs, & populate LaTeX manuscript
python scripts/compile_results_and_manuscript.py

# 6. Regenerate all tutorial visuals
python scripts/generate_github_visuals.py
```

The populated manuscript is written to [`manuscript/IodoMORPH_IEEE_12page_filled.tex`](manuscript/IodoMORPH_IEEE_12page_filled.tex) alongside [`manuscript/IodoMORPH_refs.bib`](manuscript/IodoMORPH_refs.bib).

---

## 8. Repository Structure

```text
iodomorph/
├── .github/
│   ├── workflows/ci.yml              # GitHub Actions CI (Python 3.11 & 3.12, pytest)
│   ├── ISSUE_TEMPLATE/               # Bug report & feature request templates
│   └── PULL_REQUEST_TEMPLATE.md      # Scientific & physics PR checklist
├── configs/
│   └── default.yaml                  # Primary Table II hyperparameters
├── data_real/
│   └── processed/                    # Extracted BGS CR/03/004N, Roulier 2019, Shetaya 2012 CSVs
├── docs/
│   ├── TUTORIAL.md                   # Detailed technical tutorial & code recipes
│   ├── REPRODUCIBILITY.md            # Step-by-step table-to-script reproduction guide
│   └── assets/                       # High-resolution architecture & results PNG figures
├── manuscript/
│   ├── IodoMORPH_IEEE_12page_filled.tex  # Completed IEEEtran manuscript (0 placeholders)
│   └── IodoMORPH_refs.bib                # BibTeX references
├── results/
│   ├── frozen_study_results.json     # Master frozen benchmark + Wilcoxon-Holm stats JSON
│   └── *.json                        # Per-stage raw fold/seed checkpoint JSONs
├── scripts/
│   ├── prepare_real_datasets.py      # Open-access data downloader & parser
│   ├── run_a1_ukts.py                # T1 UKTS 5-fold geographic block benchmark
│   ├── run_a2_bgs_roulier_shetaya.py # T2 BGS + T3a Roulier + T3b Shetaya benchmarks
│   ├── exp_t4_t5_process.py          # T4/T5 explicitly synthetic process & isotope suite
│   ├── run_c1_ablations.py           # Table VII 9-variant ablation runner
│   ├── run_c2_robustness_sensitivity.py  # Table VIII robustness + K-sensitivity sweep
│   ├── compile_results_and_manuscript.py # Stats + automated LaTeX table generator
│   └── generate_github_visuals.py    # Publication-grade figure generator
├── src/iodomorph/
│   ├── models/                       # All 10 IodoMORPH modules + full Algorithm 1 wrapper
│   ├── physics/                      # Differentiable water-filling projection & 3D FV simulator
│   ├── baselines/                    # All 10 Table I baselines + unified factory
│   ├── data/                         # Harmonization schema, leakage-controlled splits, loaders
│   ├── training/                     # Eq. (20) composite loss & two-stage trainer
│   ├── evaluation/                   # Metrics, Wilcoxon-Holm + bootstrap stats, experiments
│   └── cli.py                        # `iodomorph` command-line entrypoint
├── tests/                            # 36 unit, gradient, conservation & leakage tests
├── CITATION.cff                      # GitHub native citation metadata
├── CONTRIBUTING.md                   # Contributor & scientific guidelines
├── CODE_OF_CONDUCT.md                # Community standards
├── CHANGELOG.md                      # Version history
├── LICENSE                           # MIT License + BGS OGL v3.0 attribution
├── pyproject.toml                    # PEP 621 package configuration
└── requirements.txt                  # Pip dependency list
```

---

## 9. Pushing to Your GitHub Repository

After downloading and unzipping the repository archive:

```bash
unzip iodomorph-github-repo.zip
cd iodomorph

git init
git add .
git commit -m "Initial commit: IodoMORPH digital twin, real+synthetic benchmarks, and tutorial"
git branch -M main
git remote add origin https://github.com/<your-username>/iodomorph.git
git push -u origin main
```

---

## 10. Acknowledgments, Data Licenses & Citation

This research was funded by the Horizon Europe Programme under the Teaming for Excellence initiative (HORIZON-WIDERA-2022-ACCESS-01-two-stage), supporting the Centre of Excellence in Smart Forestry **"Forest 4.0,"** Grant No. **101059985**.

- **UKTSraster:** Contains British Geological Survey materials © UKRI 2023, Open Government Licence v3.0 ([doi:10.5285/76b69adf-699b-4032-a751-2db0991d55f6](https://doi.org/10.5285/76b69adf-699b-4032-a751-2db0991d55f6)).
- **Code License:** Released under the [MIT License](LICENSE).

```bibtex
@article{damasevicius2026iodomorph,
  title   = {Regime-Adaptive Neural Operator Digital Twin for Multiscale Iodine Modelling in Forest Ecosystems},
  author  = {Dama{\v{s}}evi{\v{c}}ius, Robertas and Maskeli{\={u}}nas, Rytis},
  year    = {2026},
  note    = {Centre of Excellence in Smart Forestry ``Forest 4.0'', Horizon Europe Grant No. 101059985}
}
```
