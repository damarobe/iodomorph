"""Stage C2: Table VIII Robustness & Resolution Transfer (9 conditions) + Sec. VI.E K-sensitivity sweep."""

from __future__ import annotations

import copy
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
    run_table8_robustness,
)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Stage C2: Table VIII Robustness & Resolution Transfer + K-Regime Sensitivity ===")
    ukts_data = build_real_ukts_tiles(tile_size=8, tiles_per_block=24, n_folds=5, buffer_cells=2, seed=13)
    roul_tuple = _build_roulier_arrays()
    base_cfg = make_study_iodomorph_config()

    # Train Full IodoMORPH on Fold 0 UKTS for the 2x-coarser real UKTS resolution transfer test
    _, ukts_model, ukts_pack = evaluate_variant_multi_fold(base_cfg, ukts_data, roul_tuple, n_eval_folds=1, seed=13)
    robust_results = run_table8_robustness(ukts_model, ukts_pack, seed=13)

    out_path = RESULTS / "c2_robustness_sensitivity.json"
    for cond, r in robust_results.items():
        print(
            f"  [Robust {cond:16s}] RelMAE={r['rel_mae']:.3f} PICP95={r['picp_95']:.1f}% "
            f"PCI={r['pci_pct']:.2f}% JSD={r['jsd']:.4f} rt={r['runtime_ms_per_tile']:.1f}ms"
        )

    out_path.write_text(json.dumps({"robustness": robust_results}, indent=2), encoding="utf-8")

    print("  Running Sec. VI.E sensitivity sweep over K in {2, 3, 5, 7, 9}...")
    sens_results: dict[str, dict] = {}
    for k_val in (2, 3, 5, 7, 9):
        cfg_k = copy.deepcopy(base_cfg)
        cfg_k.n_regimes = k_val
        s_k, _, _ = evaluate_variant_multi_fold(cfg_k, ukts_data, roul_tuple, n_eval_folds=1, seed=13)
        sens_results[f"K={k_val}"] = s_k
        print(f"    K={k_val}: Spatial_nMAE={s_k['spatial_nmae']:.3f}, Prof_nMAE={s_k['profile_nmae']:.3f}, JSD={s_k['jsd']:.4f}")

    payload = {
        "robustness": robust_results,
        "sensitivity_K": sens_results,
        "elapsed_s": time.perf_counter() - t0,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"=== Stage C2 COMPLETE in {payload['elapsed_s']:.1f}s -> {out_path} ===")


if __name__ == "__main__":
    main()
