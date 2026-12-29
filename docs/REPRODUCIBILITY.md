# Reproducibility Guide

This document maps every table and statistical claim in the manuscript ([`manuscript/IodoMORPH_IEEE_12page_filled.tex`](../manuscript/IodoMORPH_IEEE_12page_filled.tex)) directly to its executable script, dataset, evidence tier, and frozen JSON artifact.

---

## 1. Evidence-Tier Separation

| Evidence Tier | Sources | Role |
|---|---|---|
| **Open gridded observation** | BGS UKTS 500-m GeoTIFFs (`I`, `Al2O3`, `Br`, `CaO`, `Fe2O3`, `K2O`, `MgO`, `MnO`, `Na2O`, `P2O5`, `Se`, `SiO2`; 672,267 valid pixels) | T1 region-blocked spatial reconstruction, Table IV, Table VII spatial nMAE/CRPS, Table VIII thinning & 2× coarsening |
| **Open literature database** | BGS Report CR/03/004N (Johnson, 2003; 1,736 records, 94 publications) | T2 publication-grouped external transfer (Table IV) |
| **Published field benchmark** | Roulier et al. (2019), 48 French RENECOFOR forest sites | T3a complete site-holdout Profile MAE, PIB (Table IV), Depth EMD (Table V), Table VII Profile nMAE |
| **Published controlled benchmark** | Shetaya et al. (2012), 9 UK soils × 2 temperatures ($10^\circ\mathrm{C}, 20^\circ\mathrm{C}$) | T3b 9-soil leave-one-out $I^-$ and $IO_3^-$ kinetic RMSE (Table V) |
| **Explicitly synthetic** | `MechanisticFVSimulator` 3D reaction–transport solver (5 seeds: `13, 29, 47, 71, 101`) | Table V synthetic columns (`JSD`, wet-pulse lag, OOD-organic/acidic), Table VI long-horizon & $^{129}\mathrm{I}/^{127}\mathrm{I}$, Table VII physics audits, Table VIII 2× finer grid |

---

## 2. Hardware & Matched Compact-Width Note

- **Full Table II architecture**: Verified via `IodoMORPH(IodoMORPHConfig())` at **7,551,556 parameters** (`d_local=128, d_landscape=96, 4+4 blocks, K=5, d_K=64, flow_width=192`).
- **Multi-fold / multi-seed CPU benchmarks**: Executed on a 4-core CPU Linux VM (15 GB RAM, PyTorch CPU) at **matched compact widths** (`d_local=32, d_landscape=24, 2+2 blocks, K=5, d_K=16, flow_width=48` for IodoMORPH; hidden width `32` for all neural baselines) under identical outer splits and optimization budgets.

---

## 3. Step-by-Step Table Reproduction

| Manuscript Table | Script | Output Checkpoint | Approximate CPU Runtime |
|---|---|---|---|
| Data download & parsing | `python scripts/prepare_real_datasets.py` | `data_real/ukts/*.tif`, `data_real/processed/*.csv` | ~60 s |
| **Table IV** (UKTS columns) | `python scripts/run_a1_ukts.py` | `results/a1_ukts.json` | ~520 s |
| **Table IV** (BGS + Roulier) & **Table V** (Shetaya + Depth EMD) | `python scripts/run_a2_bgs_roulier_shetaya.py` | `results/a2_bgs_roulier_shetaya.json` | ~570 s |
| **Table V** (synthetic) & **Table VI** (long-horizon + dual isotopes) | `python scripts/exp_t4_t5_process.py` | `results/stage_b_process_isotope.json` | ~560 s |
| **Table VII** (9 ablation variants) | `python scripts/run_c1_ablations.py --max-new 9 --folds 2` | `results/c1_ablations.json` | ~18 min (checkpointed per variant) |
| **Table VIII** (9 robustness tests) + $K$ sensitivity | `python scripts/run_c2_robustness_sensitivity.py` | `results/c2_robustness_sensitivity.json` | ~430 s |
| **Master Freeze, Wilcoxon–Holm Stats & Filled TeX** | `python scripts/compile_results_and_manuscript.py` | `results/frozen_study_results.json`, `manuscript/IodoMORPH_IEEE_12page_filled.tex` | ~5 s |
| **Tutorial Visuals** | `python scripts/generate_github_visuals.py` | `docs/assets/*.png` | ~8 s |

> **Checkpointing tip:** `run_c1_ablations.py` saves progress to `results/c1_ablations.json` after every completed variant and skips already-completed variants if re-run. Pass `--max-new 3` to split across shorter CPU runs.
