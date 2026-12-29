"""Command-line interface for IodoMORPH training, evaluation, ablations, and robustness checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .baselines.factory import BASELINE_NAMES
from .config import IodoMORPHConfig, TrainConfig
from .data.synthetic import build_synthetic_suite
from .evaluation.experiments import (
    ABLATION_VARIANTS,
    ROBUSTNESS_CONDITIONS,
    evaluate_iodomorph_on_suite,
    run_ablation_study,
    run_baseline_comparison,
    run_robustness_protocol,
    run_sensitivity_sweep,
)
from .models.iodomorph import IodoMORPH
from .training.trainer import IodoMORPHTrainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="iodomorph",
        description="IodoMORPH: Regime-Adaptive Neural Operator Digital Twin for Forest Iodine Cycling",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run a compact explicitly-synthetic end-to-end benchmark.")
    p_demo.add_argument("--seed", type=int, default=13)
    p_demo.add_argument("--epochs", type=int, default=6)
    p_demo.add_argument("--out", type=str, default="results_synthetic_demo.json")

    p_ab = sub.add_parser("ablate", help="Run Table VI ablation study on explicitly-synthetic suite.")
    p_ab.add_argument("--seed", type=int, default=13)
    p_ab.add_argument("--epochs", type=int, default=5)
    p_ab.add_argument("--out", type=str, default="results_ablations.json")

    p_rob = sub.add_parser("robust", help="Run Table VII robustness and resolution-transfer tests.")
    p_rob.add_argument("--seed", type=int, default=13)
    p_rob.add_argument("--epochs", type=int, default=5)
    p_rob.add_argument("--out", type=str, default="results_robustness.json")

    p_sens = sub.add_parser("sensitivity", help="Run Sec. VI.E sensitivity sweep over K regimes.")
    p_sens.add_argument("--seed", type=int, default=13)
    p_sens.add_argument("--epochs", type=int, default=4)
    p_sens.add_argument("--out", type=str, default="results_sensitivity.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    suite = build_synthetic_suite(seed=args.seed, nz=4, height=8, width=8, n_train=6, n_val=2, n_test=2)
    m_cfg = IodoMORPHConfig.compact()
    t_cfg = TrainConfig(pretrain_epochs=2, max_epochs=args.epochs, warmup_epochs=1, patience=args.epochs)

    if args.command == "demo":
        model = IodoMORPH(m_cfg)
        trainer = IodoMORPHTrainer(t_cfg)
        hist = trainer.fit(
            model,
            train_rasters=suite.train_rasters,
            val_samples=suite.val_rasters,
            site_samples=suite.site_records,
            process_samples=suite.process_profiles,
            pretrain_samples=suite.train_rasters[:4],
            seed=args.seed,
        )
        iodo_metrics = evaluate_iodomorph_on_suite(model, suite, n_samples=4)
        base_metrics = run_baseline_comparison(
            suite,
            baseline_names=("fno", "pino", "kno", "mechanistic_fv", "xgboost"),
            compact=True,
            epochs=args.epochs,
            seed=args.seed,
        )
        payload = {
            "evidence_tier": "explicitly_synthetic",
            "seed": args.seed,
            "iodomorph_train_best_val": hist.best_val_score,
            "iodomorph": iodo_metrics,
            "baselines": base_metrics,
        }
    elif args.command == "ablate":
        payload = {
            "evidence_tier": "explicitly_synthetic",
            "seed": args.seed,
            "ablations": run_ablation_study(suite, m_cfg, t_cfg, variants=ABLATION_VARIANTS, seed=args.seed, eval_samples=4),
        }
    elif args.command == "robust":
        model = IodoMORPH(m_cfg)
        IodoMORPHTrainer(t_cfg).fit(model, suite.train_rasters, suite.val_rasters, seed=args.seed)
        payload = {
            "evidence_tier": "explicitly_synthetic",
            "seed": args.seed,
            "robustness": run_robustness_protocol(model, suite.test_rasters, n_samples=4, conditions=ROBUSTNESS_CONDITIONS),
        }
    elif args.command == "sensitivity":
        payload = {
            "evidence_tier": "explicitly_synthetic",
            "seed": args.seed,
            "sensitivity": run_sensitivity_sweep(suite, m_cfg, t_cfg, "n_regimes", [2, 3, 5, 7], seed=args.seed),
        }
    else:
        raise ValueError(f"Unknown command {args.command}")

    out_path = Path(args.out)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
