# Changelog

All notable changes to **IodoMORPH** are documented in this file.

## [0.1.0] - 2026-12-29

### Added
- Complete PyTorch implementation of **IodoMORPH** (Algorithm 1, 7.55M-parameter Table II configuration + matched compact CPU configuration):
  - Multi-resolution evidence encoder with Fourier spatial, log-depth, and seasonal/elapsed-time features and density-normalized point splatting.
  - Unsupervised redox–organic regime router (`K=5`) with entropy and 3D total-variation smoothness regularization.
  - Coupled local–landscape regime-morphing spectral neural operator with geographic cross-attention.
  - Stable Koopman latent memory with matrix-exponential propagation and interpretable time scales `tau_j`.
  - Directional hydrological attention over 3D 7-neighbor stencils.
  - Context-dependent 5-species switching operator and atmosphere–canopy–soil volatilization gateway.
  - Residual optimal-transport conditional flow-matching posterior assimilator.
  - Shared dual-isotope (`127I` / `129I`) operator with rank-8 adapters and analytical `129I` radioactive decay.
  - Differentiable FP32/FP64 weighted water-filling conservative finite-volume projection with exact IFT backward pass, pre-projection MCE, and PCI diagnostics.
  - Support-aware probabilistic decoders (log-space Student-t, left-censored BDL, LogNormal isotope ratio).
- Mass-conserving 3D finite-volume mechanistic simulator (`MechanisticFVSimulator`).
- All 10 Table I baselines (`XGBoost`, `GRU-D`, `Transformer`, `Neural CDE`, `FNO`, `DeepONet`, `Koopman AE`, `KNO`, `PINO`, `Mechanistic FV`).
- Open-access real dataset ingestion pipeline (`BGS UKTS 500-m GeoTIFFs`, `BGS CR/03/004N`, `Roulier et al. 2019`, `Shetaya et al. 2012`) and leakage-controlled splits.
- Complete frozen study results (`results/frozen_study_results.json`) with paired Wilcoxon–Holm and 10,000-replicate circular block-bootstrap CIs, plus populated IEEE manuscript (`manuscript/IodoMORPH_IEEE_12page_filled.tex`).
- 36 unit & physics verification tests (`tests/`), CLI (`iodomorph`), GitHub Actions CI, visual diagrams, and detailed tutorials.
