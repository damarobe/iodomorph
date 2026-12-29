"""Stage C1: Table VII Ablation Study (all 9 variants, checkpointed after every variant)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_ablations_robustness import (
    RESULTS,
    _build_roulier_arrays,
    build_real_ukts_tiles,
    evaluate_variant_multi_fold,
    make_study_iodomorph_config,
)
from iodomorph.evaluation.experiments import ABLATION_VARIANTS


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=5)
    ap.add_argument("--folds", type=int, default=2)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"=== Stage C1: Table VII Ablation Study (up to {args.max_new} variants, {args.folds} folds each) ===")
    ukts_data = build_real_ukts_tiles(tile_size=8, tiles_per_block=24, n_folds=5, buffer_cells=2, seed=13)
    roul_tuple = _build_roulier_arrays()
    base_cfg = make_study_iodomorph_config()

    out_path = RESULTS / "c1_ablations.json"
    ablation_results: dict[str, dict] = {}
    if out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        ablation_results = prev.get("ablations", {})

    ran_now = 0
    for var in ABLATION_VARIANTS:
        if var in ablation_results:
            print(f"  [Skip already completed] {var}")
            continue
        if ran_now >= args.max_new:
            break
        tv = time.perf_counter()
        cfg = base_cfg.as_ablation(var)
        summary, _, _ = evaluate_variant_multi_fold(cfg, ukts_data, roul_tuple, n_eval_folds=args.folds, seed=13)
        ablation_results[var] = summary
        ran_now += 1
        out_path.write_text(
            json.dumps(
                {
                    "ablations": ablation_results,
                    "completed": len(ablation_results),
                    "elapsed_s": time.perf_counter() - t0,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        pci_s = f"{summary['pci_pct']:.2f}%" if summary["pci_pct"] is not None else "--"
        print(
            f"  [Ablation {var:28s}] Spatial_nMAE={summary['spatial_nmae']:.3f} Prof_nMAE={summary['profile_nmae']:.3f} "
            f"JSD={summary['jsd']:.4f} CRPS={summary['crps']:.3f} MCE={summary['mce_pct']:.1f}% "
            f"PCI={pci_s} Drift={summary['drift_100y_pct']:.3f}% ({time.perf_counter()-tv:.1f}s)"
        )

    print(f"=== Stage C1 COMPLETE in {time.perf_counter()-t0:.1f}s -> {out_path} ===")


if __name__ == "__main__":
    main()
