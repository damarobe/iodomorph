"""Complete evaluation metrics suite (Sec. IV.D & Tables IV-VII)."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.stats import norm, t as student_t, wasserstein_distance


def mae(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None = None) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    diff = np.abs(yt - yp)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if not np.any(m):
            return 0.0
        return float(np.mean(diff[m]))
    return float(np.mean(diff))


def rmse(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None = None) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    sq = (yt - yp) ** 2
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if not np.any(m):
            return 0.0
        return float(np.sqrt(np.mean(sq[m])))
    return float(np.sqrt(np.mean(sq)))


def nmae(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None = None, eps: float = 1e-8) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        denom = float(np.mean(np.abs(yt[m]))) if np.any(m) else 1.0
    else:
        denom = float(np.mean(np.abs(yt)))
    return mae(y_true, y_pred, mask=mask) / (denom + eps)


def r2_score(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None = None) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        yt = yt[m]
        yp = yp[m]
    if yt.size < 2:
        return 0.0
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def crps_ensemble(
    y_true: np.ndarray,
    ensemble: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Empirical ensemble CRPS (Gneiting & Raftery 2007).

    Args:
        y_true: Target array of shape (...).
        ensemble: Predictive samples of shape (M, ...).
    """
    yt = np.asarray(y_true, dtype=np.float64)
    ens = np.asarray(ensemble, dtype=np.float64)
    m = ens.shape[0]
    if m == 1:
        return mae(yt, ens[0], mask=mask)

    term1 = np.mean(np.abs(ens - yt[None, ...]), axis=0)
    # Pairwise |x_i - x_j| computed in O(M log M) via sorted ensemble
    ens_sorted = np.sort(ens, axis=0)
    weights = (2.0 * np.arange(m, dtype=np.float64) - m + 1.0).reshape((m,) + (1,) * yt.ndim)
    term2 = np.sum(weights * ens_sorted, axis=0) / float(m * m)
    crps_map = term1 - term2
    if mask is not None:
        bm = np.asarray(mask, dtype=bool)
        return float(np.mean(crps_map[bm])) if np.any(bm) else 0.0
    return float(np.mean(crps_map))


def crps_gaussian(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Closed-form CRPS for Gaussian predictive distribution N(mu, sigma^2)."""
    yt = np.asarray(y_true, dtype=np.float64)
    m = np.asarray(mu, dtype=np.float64)
    s = np.clip(np.asarray(sigma, dtype=np.float64), 1e-6, None)
    z = (yt - m) / s
    vals = s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / math.sqrt(math.pi))
    return float(np.mean(vals))


def picp_and_mpiw(
    y_true: np.ndarray,
    mu_log: np.ndarray,
    sigma_log: np.ndarray,
    nu: np.ndarray | float = 15.0,
    alpha: float = 0.05,
    mask: np.ndarray | None = None,
    eps: float = 1e-6,
) -> tuple[float, float]:
    """95% Prediction-Interval Coverage Probability (PICP_95 %) and Mean Interval Width (MPIW).

    Intervals are constructed from the log-space Student-t predictive distribution
    and mapped back to physical concentration space via exp().
    """
    yt = np.asarray(y_true, dtype=np.float64)
    mu = np.asarray(mu_log, dtype=np.float64)
    sig = np.clip(np.asarray(sigma_log, dtype=np.float64), 1e-5, None)
    df = np.clip(np.asarray(nu, dtype=np.float64), 2.1, 100.0)
    q = student_t.ppf(1.0 - 0.5 * alpha, df=df)
    lo = np.exp(np.clip(mu - q * sig, -20.0, 20.0))
    hi = np.exp(np.clip(mu + q * sig, -20.0, 20.0))

    inside = (yt >= lo - eps) & (yt <= hi + eps)
    width = hi - lo
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if not np.any(m):
            return 0.0, 0.0
        return float(100.0 * np.mean(inside[m])), float(np.mean(width[m]))
    return float(100.0 * np.mean(inside)), float(np.mean(width))


def student_t_nll_np(
    y_true: np.ndarray,
    mu_log: np.ndarray,
    sigma_log: np.ndarray,
    nu: np.ndarray | float = 15.0,
    mask: np.ndarray | None = None,
    eps: float = 1e-6,
) -> float:
    """Negative log likelihood of log-space Student-t predictive distribution."""
    y_log = np.log(np.clip(np.asarray(y_true, dtype=np.float64), eps, None))
    mu = np.asarray(mu_log, dtype=np.float64)
    sig = np.clip(np.asarray(sigma_log, dtype=np.float64), 1e-5, None)
    df = np.clip(np.asarray(nu, dtype=np.float64), 2.1, 100.0)
    ll = student_t.logpdf(y_log, df=df, loc=mu, scale=sig)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        return float(-np.mean(ll[m])) if np.any(m) else 0.0
    return float(-np.mean(ll))


def ssim_2d(y_true: np.ndarray, y_pred: np.ndarray, win_size: int = 3) -> float:
    """Structural Similarity Index (SSIM) over 2D iodine rasters (Sec. IV.D)."""
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    data_range = float(max(a.max() - a.min(), 1e-6))
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu_a = uniform_filter(a, size=win_size)
    mu_b = uniform_filter(b, size=win_size)
    var_a = np.maximum(uniform_filter(a * a, size=win_size) - mu_a * mu_a, 0.0)
    var_b = np.maximum(uniform_filter(b * b, size=win_size) - mu_b * mu_b, 0.0)
    cov_ab = uniform_filter(a * b, size=win_size) - mu_a * mu_b

    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    return float(np.mean(num / np.clip(den, 1e-12, None)))


def empirical_semivariogram(field_2d: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """Isotropic empirical semivariogram gamma(h) = 0.5 * E[(Z(x+h) - Z(x))^2] over integer pixel lags."""
    z = np.asarray(field_2d, dtype=np.float64)
    h, w = z.shape
    m_lag = max_lag or max(2, min(h, w) // 2)
    gammas = []
    for lag in range(1, m_lag + 1):
        diffs = []
        if lag < w:
            diffs.append((z[:, lag:] - z[:, :-lag]).ravel())
        if lag < h:
            diffs.append((z[lag:, :] - z[:-lag, :]).ravel())
        if diffs:
            all_d = np.concatenate(diffs)
            gammas.append(0.5 * float(np.mean(all_d * all_d)))
        else:
            gammas.append(0.0)
    return np.asarray(gammas, dtype=np.float64)


def semivariogram_error(y_true: np.ndarray, y_pred: np.ndarray, max_lag: int | None = None) -> float:
    """Mean absolute error between true and predicted empirical semivariograms (exposes over-smoothing)."""
    g_true = empirical_semivariogram(y_true, max_lag=max_lag)
    g_pred = empirical_semivariogram(y_pred, max_lag=max_lag)
    return float(np.mean(np.abs(g_true - g_pred)))


def jsd_species(
    p_true: np.ndarray,
    p_pred: np.ndarray,
    axis: int = 0,
    eps: float = 1e-8,
) -> float:
    """Jensen-Shannon divergence between species-fraction distributions (Eq. 27)."""
    pt = np.clip(np.asarray(p_true, dtype=np.float64), eps, None)
    pt = pt / np.sum(pt, axis=axis, keepdims=True)
    pp = np.clip(np.asarray(p_pred, dtype=np.float64), eps, None)
    pp = pp / np.sum(pp, axis=axis, keepdims=True)
    m = 0.5 * (pt + pp)
    kl_pm = np.sum(pt * np.log(pt / m), axis=axis)
    kl_qm = np.sum(pp * np.log(pp / m), axis=axis)
    return float(np.mean(0.5 * (kl_pm + kl_qm)))


def profile_integral_bias(
    i_true: np.ndarray,
    i_pred: np.ndarray,
    dz: np.ndarray | None = None,
    eps: float = 1e-8,
) -> float:
    """Profile Integral Bias PIB (%) (Eq. 28): 100 * (sum I_hat dz - sum I dz) / (sum I dz + eps).

    Expects depth axis at dim=0: shape (Nz, ...).
    """
    it = np.asarray(i_true, dtype=np.float64)
    ip = np.asarray(i_pred, dtype=np.float64)
    nz = it.shape[0]
    w = np.ones(nz, dtype=np.float64) if dz is None else np.asarray(dz, dtype=np.float64).reshape(nz)
    w = w.reshape((nz,) + (1,) * (it.ndim - 1))
    int_t = np.sum(it * w, axis=0)
    int_p = np.sum(ip * w, axis=0)
    pib = 100.0 * (int_p - int_t) / (int_t + eps)
    return float(np.mean(pib))


def depth_emd(
    i_true: np.ndarray,
    i_pred: np.ndarray,
    z_coords: np.ndarray | None = None,
    dz: np.ndarray | None = None,
) -> float:
    """Earth-Mover Distance (1D Wasserstein-1) across vertical depth distribution (Table V)."""
    it = np.asarray(i_true, dtype=np.float64)
    ip = np.asarray(i_pred, dtype=np.float64)
    nz = it.shape[0]
    z = np.linspace(0.0, 1.0, nz) if z_coords is None else np.asarray(z_coords, dtype=np.float64).reshape(nz)
    w = np.ones(nz, dtype=np.float64) if dz is None else np.asarray(dz, dtype=np.float64).reshape(nz)

    it_2d = it.reshape(nz, -1)
    ip_2d = ip.reshape(nz, -1)
    emds = []
    for col in range(it_2d.shape[1]):
        mt = np.clip(it_2d[:, col] * w, 0.0, None)
        mp = np.clip(ip_2d[:, col] * w, 0.0, None)
        st, sp = float(mt.sum()), float(mp.sum())
        if st > 1e-12 and sp > 1e-12:
            emds.append(float(wasserstein_distance(z, z, u_weights=mt / st, v_weights=mp / sp)))
    return float(np.mean(emds)) if emds else 0.0


def wet_pulse_lag_error(
    times: np.ndarray,
    deep_true: np.ndarray,
    deep_pred: np.ndarray,
) -> float:
    """Absolute timing error |t_peak_pred - t_peak_true| for deep-layer wet-pulse response."""
    t = np.asarray(times, dtype=np.float64)
    idx_t = int(np.argmax(deep_true))
    idx_p = int(np.argmax(deep_pred))
    return float(abs(t[idx_p] - t[idx_t]))


def non_negative_rate(state_pred: np.ndarray) -> float:
    arr = np.asarray(state_pred, dtype=np.float64)
    return float(np.mean(arr >= 0.0))


def zero_forcing_drift_pct(b_init: float, b_final: float, eps: float = 1e-8) -> float:
    """Percent inventory drift under zero net external forcing (Table V / VI)."""
    return float(100.0 * abs(b_final - b_init) / (abs(b_init) + eps))


def tau_relative_error_pct(tau_true: float, tau_pred_modes: np.ndarray, eps: float = 1e-8) -> float:
    """Relative error (%) of the dominant (slowest) recoverable Koopman time scale."""
    modes = np.asarray(tau_pred_modes, dtype=np.float64).ravel()
    if modes.size == 0:
        return 100.0
    # Compare slowest recovered mode (or closest persistent mode) against known synthetic tau
    slow_pred = float(np.max(modes))
    return float(100.0 * abs(slow_pred - tau_true) / (abs(tau_true) + eps))


def log_isotope_ratio_mae(
    ratio_true: np.ndarray,
    ratio_pred: np.ndarray,
    eps: float = 1e-15,
) -> float:
    rt = np.log10(np.clip(np.asarray(ratio_true, dtype=np.float64), eps, None))
    rp = np.log10(np.clip(np.asarray(ratio_pred, dtype=np.float64), eps, None))
    return float(np.mean(np.abs(rt - rp)))


def isotope_direction_consistency(
    ratio_base_true: np.ndarray,
    ratio_pert_true: np.ndarray,
    ratio_base_pred: np.ndarray,
    ratio_pert_pred: np.ndarray,
) -> float:
    """Fraction of deposition perturbations where predicted ratio change matches true sign."""
    dt = np.sign(np.asarray(ratio_pert_true) - np.asarray(ratio_base_true))
    dp = np.sign(np.asarray(ratio_pert_pred) - np.asarray(ratio_base_pred))
    return float(np.mean(dt == dp))
