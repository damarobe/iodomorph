"""Tests for leakage-controlled spatial splits, buffer zones, train-only scaling, and real data loaders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

from iodomorph.data.loaders import (
    load_bgs_literature_csv,
    load_french_profiles_csv,
    load_incubation_csv,
)
from iodomorph.data.splits import (
    TrainOnlyScaler,
    coast_to_interior_split,
    group_kfold_split,
    leave_one_group_out_splits,
    spatial_block_kfold_splits,
)


def test_spatial_block_splits_enforce_two_cell_buffer():
    splits = spatial_block_kfold_splits(height=20, width=30, n_folds=5, buffer_cells=2)
    assert len(splits) == 5

    struct_2 = np.ones((5, 5), dtype=bool)
    for sp in splits:
        # Disjoint partitions
        assert not np.any(sp.train_mask & sp.test_mask)
        assert not np.any(sp.train_mask & sp.val_mask)
        assert not np.any(sp.val_mask & sp.test_mask)
        # Strict >= 2-cell Chebyshev separation between test and train/val
        test_halo = binary_dilation(sp.test_mask, structure=struct_2)
        assert not np.any(sp.train_mask & test_halo)
        assert not np.any(sp.val_mask & test_halo)
        # Buffer mask accounts for excluded cells
        assert np.all(sp.train_mask | sp.val_mask | sp.test_mask | sp.buffer_mask)


def test_coast_to_interior_and_group_splits():
    dist = np.tile(np.linspace(0.0, 100.0, 25), (15, 1))
    sp = coast_to_interior_split(dist, buffer_cells=2)
    assert sp.test_mask.sum() > 0
    assert sp.train_mask.sum() > 0
    assert dist[sp.test_mask].max() < dist[sp.train_mask].min()

    groups = ["pubA", "pubA", "pubB", "pubC", "pubD", "pubE", "pubE"]
    folds = group_kfold_split(groups, n_folds=5, seed=13)
    for tr, va, te in folds:
        g_tr = set(np.asarray(groups)[tr])
        g_va = set(np.asarray(groups)[va])
        g_te = set(np.asarray(groups)[te])
        assert g_tr.isdisjoint(g_te)
        assert g_tr.isdisjoint(g_va)
        assert g_va.isdisjoint(g_te)

    logo = leave_one_group_out_splits(groups)
    assert len(logo) == 5


def test_train_only_scaler_never_sees_test_outliers():
    x = np.ones((10, 10, 2), dtype=np.float64)
    train_mask = np.zeros((10, 10), dtype=bool)
    train_mask[:, :6] = True
    x[:, 6:, :] = 1e6  # Extreme test-region values

    scaler = TrainOnlyScaler().fit(x, mask=train_mask)
    assert abs(scaler.mean_[0] - 1.0) < 1e-8


def test_csv_loaders_censoring_and_digitized_filtering(tmp_path: Path):
    bgs_csv = tmp_path / "bgs.csv"
    bgs_csv.write_text(
        "publication,site,lat,lon,depth_cm,iodine_mg_kg\n"
        "Pub1,S1,52.1,-1.2,15,4.5\n"
        "Pub1,S1,52.1,-1.2,15,4.5\n"  # duplicate site row
        "Pub2,S2,53.0,-2.0,15,<0.2\n",
        encoding="utf-8",
    )
    recs = load_bgs_literature_csv(bgs_csv, collapse_site_duplicates=True)
    assert len(recs) == 2
    assert bool(recs[0].is_censored[0]) is False
    assert bool(recs[1].is_censored[0]) is True
    assert abs(float(recs[1].detection_limit[0]) - 0.2) < 1e-6

    prof_csv = tmp_path / "roulier.csv"
    prof_csv.write_text(
        "site,z_top_m,z_bot_m,iodine_mg_kg,is_digitized,digitized_verified\n"
        "SiteA,0.0,0.05,8.2,False,True\n"
        "SiteB,0.0,0.05,6.1,True,False\n",
        encoding="utf-8",
    )
    profs = load_french_profiles_csv(prof_csv, exclude_unverified_digitized=True)
    assert len(profs) == 1
    assert profs[0].group_id == "SiteA"

    inc_csv = tmp_path / "shetaya.csv"
    inc_csv.write_text(
        "soil_id,t_days,temp_C,I_minus_frac,IO3_minus_frac,org_frac\n"
        "Soil1,1.0,20,0.6,0.2,0.2\n"
        "Soil1,7.0,20,0.3,0.1,0.6\n",
        encoding="utf-8",
    )
    incs = load_incubation_csv(inc_csv)
    assert len(incs) == 2
    assert incs[0].group_id == "Soil1"
