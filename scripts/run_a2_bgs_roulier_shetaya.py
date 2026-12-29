"""Stage A2: Real BGS CR/03/004N (T2), Roulier 2019 French profiles (T3a), and Shetaya 2012 kinetics (T3b)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_t1_t2_t3_real import (
    RESULTS,
    run_t2_bgs_transfer,
    run_t3_roulier_profiles,
    run_t3_shetaya_kinetics,
)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Stage A2: Real BGS CR/03/004N, Roulier 2019 Profiles, Shetaya 2012 Kinetics ===")
    t2_bgs = run_t2_bgs_transfer(seed=13)
    out_path = RESULTS / "a2_bgs_roulier_shetaya.json"
    out_path.write_text(json.dumps({"t2_bgs": t2_bgs}, indent=2), encoding="utf-8")

    t3a_roul = run_t3_roulier_profiles(seed=13)
    out_path.write_text(json.dumps({"t2_bgs": t2_bgs, "t3a_roulier": t3a_roul}, indent=2), encoding="utf-8")

    t3b_shet = run_t3_shetaya_kinetics(seed=13)
    payload = {
        "evidence_tiers": {
            "T2_BGS": "open_literature_database (BGS CR/03/004N, 1,736 records, 94 publications)",
            "T3a_Roulier": "published_field_benchmark (Roulier et al. 2019, 48 French RENECOFOR sites)",
            "T3b_Shetaya": "published_controlled_benchmark (Shetaya et al. 2012, 9 UK soils x 2 temperatures)",
        },
        "t2_bgs": t2_bgs,
        "t3a_roulier": t3a_roul,
        "t3b_shetaya": t3b_shet,
        "elapsed_s": time.perf_counter() - t0,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"=== Stage A2 COMPLETE in {payload['elapsed_s']:.1f}s -> {out_path} ===")


if __name__ == "__main__":
    main()
