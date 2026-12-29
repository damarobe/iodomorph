"""Tests for evaluation metrics, statistical comparisons, and end-to-end training/robustness pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from iodomorph.cli import main as cli_main
from iodomorph.config import IodoMORPHConfig, TrainConfig
from iodomorph.data.synthetic import build_synthetic_suite
from iodomorph.evaluation.experiments import (
    evaluate_iodomorph_on_suite,
    run_robustness_protocol,
)
from iodomorph.evaluation.metrics import (
    crps_ensemble,
    depth_emd,
    isotope_direction_consistency,
    jsd_species,
    log_isotope_ratio_mae,
    picp_and_mpiw,
    profile_integral_bias,
    semivariogram_error,
    ssim_2d,
    wet_pulse_lag_error,
)
from iodomorph.evaluation.statistics import (
    block_bootstrap_ci,
    holm_bonferroni,
    render_latex_table,
    wilcoxon_holm_compare,
)
from iodomorph.models.iodomorph import IodoMORPH
from iodomorph.training.trainer import IodoMORPHTrainer


def test_metrics_analytical_properties():
    y = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0]])
    assert abs(ssim_2d(y, y) - 1.0) < 1e-6
    assert abs(semivariogram_error(y, y)) < 1e-12
    assert abs(crps_ensemble(y, np.stack([y, y, y], axis=0))) < 1e-12

    p = np.array([0.2, 0.3, 0.5])
    assert abs(jsd_species(p, p, axis=0)) < 1e-12
    assert jsd_species(p, np.array([0.5, 0.3, 0.2]), axis=0) > 0.0

    prof = np.array([10.0, 5.0, 2.0, 1.0])
    assert abs(profile_integral_bias(prof, prof * 1.1) - 10.0) < 1e-6
    assert abs(depth_emd(prof, prof)) < 1e-12
    assert depth_emd(prof, prof[::-1]) > 0.2

    assert wet_pulse_lag_error(np.array([1, 3, 7, 14]), np.array([1, 5, 2, 1]), np.array([1, 2, 6, 1])) == 4.0
    assert log_isotope_ratio_mae(np.array([1e-8]), np.array([1e-7])) == 1.0
    assert isotope_direction_consistency(np.array([1.0, 1.0]), np.array([2.0, 0.5]), np.array([1.0, 1.0]), np.array([1.5, 0.8])) == 1.0

    # Calibration check: draws from exact log-normal/t should have ~95% coverage
    rng = np.random.default_rng(13)
    mu = np.zeros(2000)
    sig = np.full(2000, 0.2)
    y_sim = np.exp(rng.normal(mu, sig))
    picp, mpiw = picp_and_mpiw(y_sim, mu, sig, nu=50.0)
    assert 92.0 < picp < 98.0
    assert mpiw > 0.0


def test_statistical_tests_and_latex_renderer():
    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    assert len(adj) == 4
    assert adj[0] == 0.04

    rng = np.random.default_rng(13)
    ours = rng.normal(0.5, 0.05, size=25)
    b1 = ours + rng.normal(0.15, 0.02, size=25)
    b2 = ours + rng.normal(0.05, 0.02, size=25)
    comps = wilcoxon_holm_compare(ours, {"FNO": b1, "PINO": b2}, metric_name="MAE", n_bootstrap=2000)
    assert len(comps) == 2
    assert comps[0].mean_diff < 0.0
    assert comps[0].ci_high < 0.0
    assert comps[0].holm_p < 0.01

    lo, hi = block_bootstrap_ci(ours - b1, n_replicates=1000, block_length=3)
    assert lo < hi < 0.0

    tex = render_latex_table(
        rows={"FNO": {"mae": (0.65, 0.05)}, "IodoMORPH": {"mae": (0.50, 0.04)}},
        columns=[("mae", "MAE$\\downarrow$", "low")],
        caption="Test table",
        label="tab:test",
    )
    assert r"\textbf{0.500$\pm$0.040}" in tex
    assert r"\underline{0.650$\pm$0.050}" in tex


def test_end_to_end_training_and_robustness_pipeline(tmp_path: Path):
    suite = build_synthetic_suite(seed=13, nz=3, height=6, width=6, n_train=4, n_val=2, n_test=2)
    model = IodoMORPH(IodoMORPHConfig.compact())
    trainer = IodoMORPHTrainer(TrainConfig(pretrain_epochs=1, max_epochs=2, warmup_epochs=1, patience=5))
    hist = trainer.fit(
        model,
        train_rasters=suite.train_rasters,
        val_samples=suite.val_rasters,
        site_samples=suite.site_records[:2],
        process_samples=suite.process_profiles[:2],
        pretrain_samples=suite.train_rasters[:2],
        cal_samples=suite.val_rasters,
        seed=13,
    )
    assert len(hist.train_losses) == 2
    assert all(np.isfinite(l) for l in hist.train_losses)

    metrics = evaluate_iodomorph_on_suite(model, suite, n_samples=2)
    assert metrics["non_negative_rate"] == 1.0
    assert metrics["drift_100y_pct"] < 1e-3  # Exact zero-forcing conservation via projection!

    rob = run_robustness_protocol(
        model,
        suite.test_rasters,
        n_samples=2,
        conditions=("full_info", "thin_50", "no_speciation", "no_soc_doc", "coarser_2x", "finer_2x"),
    )
    assert set(rob.keys()) == {"full_info", "thin_50", "no_speciation", "no_soc_doc", "coarser_2x", "finer_2x"}
    assert abs(rob["full_info"]["rel_mae"] - 1.0) < 1e-6

    # Smoke-test CLI demo command
    out_json = tmp_path / "demo.json"
    rc = cli_main(["demo", "--epochs", "1", "--out", str(out_json)])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["evidence_tier"] == "explicitly_synthetic"
    assert "iodomorph" in data and "baselines" in data
