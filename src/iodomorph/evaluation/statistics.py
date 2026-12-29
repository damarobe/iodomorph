"""Statistical evaluation and LaTeX table automation (Sec. IV.D & VI.F).

Implements:
- Fold-seed unit summarization (mean +/- std)
- Paired Wilcoxon signed-rank test with Holm-Bonferroni correction within metric family
- 10,000-replicate block-bootstrap confidence intervals (preserving autocorrelation)
- Frozen-result JSON -> IEEEtran LaTeX table generator with best/second-best formatting
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon


@dataclass
class PairwiseComparison:
    baseline_name: str
    metric_name: str
    mean_diff: float
    ci_low: float
    ci_high: float
    raw_p: float
    holm_p: float
    effect_size_d: float


def summarize_fold_seed(values: np.ndarray) -> tuple[float, float]:
    """Return (mean, std) across matched fold-seed units."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0, 0.0
    ddof = 1 if arr.size > 1 else 0
    return float(np.mean(arr)), float(np.std(arr, ddof=ddof))


def block_bootstrap_ci(
    diffs: np.ndarray,
    n_replicates: int = 10000,
    block_length: int = 2,
    confidence: float = 0.95,
    seed: int = 13,
) -> tuple[float, float]:
    """Circular moving-block bootstrap CI preserving spatial/temporal autocorrelation."""
    x = np.asarray(diffs, dtype=np.float64).ravel()
    n = x.size
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return float(x[0]), float(x[0])

    b_len = max(1, min(block_length, n))
    n_blocks = int(np.ceil(n / b_len))
    rng = np.random.default_rng(seed)

    starts = rng.integers(0, n, size=(n_replicates, n_blocks))
    offsets = np.arange(b_len, dtype=np.int64)
    # Vectorized circular block indexing -> (n_replicates, n_blocks * b_len) -> trim to n
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    samples = x[idx.reshape(n_replicates, -1)[:, :n]]
    boot_means = samples.mean(axis=1)

    alpha = 1.0 - confidence
    lo, hi = np.quantile(boot_means, [0.5 * alpha, 1.0 - 0.5 * alpha])
    return float(lo), float(hi)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm (1979) step-down sequentially rejective multiple-testing correction."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        adj = float(p_values[orig_idx]) * (m - rank)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = min(1.0, running_max)
    return adjusted.tolist()


def wilcoxon_holm_compare(
    iodomorph_scores: np.ndarray,
    baseline_scores: dict[str, np.ndarray],
    metric_name: str,
    n_bootstrap: int = 10000,
    block_length: int = 2,
    seed: int = 13,
) -> list[PairwiseComparison]:
    """Paired Wilcoxon signed-rank + Holm correction + block-bootstrap CIs vs each baseline."""
    ours = np.asarray(iodomorph_scores, dtype=np.float64).ravel()
    names = list(baseline_scores.keys())
    raw_ps: list[float] = []
    diffs_map: dict[str, np.ndarray] = {}

    for name in names:
        other = np.asarray(baseline_scores[name], dtype=np.float64).ravel()
        if other.size != ours.size:
            raise ValueError(f"Mismatched fold-seed length for '{name}': {other.size} vs {ours.size}")
        diff = ours - other
        diffs_map[name] = diff
        if np.allclose(diff, 0.0):
            raw_ps.append(1.0)
        else:
            _, pval = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
            raw_ps.append(float(pval))

    holm_ps = holm_bonferroni(raw_ps)
    results: list[PairwiseComparison] = []
    for i, name in enumerate(names):
        diff = diffs_map[name]
        mean_d = float(np.mean(diff))
        std_d = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
        eff = mean_d / (std_d + 1e-12)
        lo, hi = block_bootstrap_ci(diff, n_replicates=n_bootstrap, block_length=block_length, seed=seed + i)
        results.append(
            PairwiseComparison(
                baseline_name=name,
                metric_name=metric_name,
                mean_diff=mean_d,
                ci_low=lo,
                ci_high=hi,
                raw_p=raw_ps[i],
                holm_p=holm_ps[i],
                effect_size_d=eff,
            )
        )
    return results


def render_latex_table(
    rows: dict[str, dict[str, tuple[float, float] | float | None]],
    columns: list[tuple[str, str, str]],
    caption: str,
    label: str,
    evidence_note: str = "Explicitly synthetic verification suite.",
) -> str:
    """Generate IEEEtran booktabs LaTeX table with bold best & underlined second-best values.

    Args:
        rows: Mapping method_name -> {metric_key: (mean, std) or float or None}.
        columns: List of (metric_key, header_label, direction) where direction in
            {'low', 'high', 'target_95', 'none'}.
    """
    methods = list(rows.keys())
    best_idx: dict[str, str | None] = {}
    second_idx: dict[str, str | None] = {}

    for key, _, direction in columns:
        if direction == "none":
            best_idx[key] = None
            second_idx[key] = None
            continue
        scored = []
        for m in methods:
            v = rows[m].get(key)
            if v is None:
                continue
            val = v[0] if isinstance(v, tuple) else float(v)
            if not np.isfinite(val):
                continue
            rank_val = val if direction == "low" else (-val if direction == "high" else abs(val - 95.0))
            scored.append((rank_val, m))
        scored.sort(key=lambda x: x[0])
        best_idx[key] = scored[0][1] if len(scored) >= 1 else None
        second_idx[key] = scored[1][1] if len(scored) >= 2 else None

    col_spec = "l" + "c" * len(columns)
    headers = " & ".join(["Method"] + [hdr for _, hdr, _ in columns])
    lines = [
        r"\begin{table*}[t]",
        f"\\caption{{{caption} ({evidence_note})}}",
        f"\\label{{{label}}}",
        r"\centering",
        r"\footnotesize",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        f"{headers} \\\\",
        r"\midrule",
    ]
    for m in methods:
        cells = [m]
        for key, _, _ in columns:
            v = rows[m].get(key)
            if v is None:
                cells.append("--")
                continue
            if isinstance(v, tuple):
                txt = f"{v[0]:.3f}$\\pm${v[1]:.3f}"
            else:
                txt = f"{float(v):.3f}"
            if best_idx[key] == m:
                txt = f"\\textbf{{{txt}}}"
            elif second_idx[key] == m:
                txt = f"\\underline{{{txt}}}"
            cells.append(txt)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)
