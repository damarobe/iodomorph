# Contributing to IodoMORPH

Thank you for your interest in contributing to **IodoMORPH**! We welcome bug reports, new real-world iodine/biogeochemical dataset loaders, additional operator baselines, and documentation improvements.

## Development Setup

```bash
git clone https://github.com/<your-username>/iodomorph.git
cd iodomorph
python -m venv .venv
source .venv/bin/activate
pip install -e ".[geo,dev]"
pytest -v
```

## Scientific & Engineering Guidelines

1. **Preserve Evidence-Tier Separation**: Never blend explicitly synthetic simulator trajectories with real empirical test splits or present synthetic metrics as empirical observations.
2. **Maintain Leakage Controls**: Spatial benchmarks must keep contiguous held-out geographic blocks with buffer zones (`>= 2` raster cells) and train-only scaling (`TrainOnlyScaler`); literature/profile/incubation benchmarks must group strictly by publication, forest site, or soil ID.
3. **Verify Conservation & Gradients**: Any changes to `src/iodomorph/physics/projection.py` or `simulator.py` must pass `pytest tests/test_projection.py tests/test_simulator.py`, including finite-difference `gradcheck`.
4. **Keep Large External Assets Out of Git**: Download raw GeoTIFFs and third-party PDFs via `scripts/prepare_real_datasets.py` rather than committing them.

## Submitting a Pull Request

1. Create a feature branch (`git checkout -b feat/my-improvement`).
2. Add unit tests covering your changes.
3. Ensure `pytest -v` passes with zero failures.
4. Open a pull request using the repository PR template.
