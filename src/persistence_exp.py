"""Controlled exogenous order-flow persistence & autocorrelation diagnostics module.

Preserves frozen observed event timestamps (exchange_ts) and trade quantities (qty)
while generating calibrated AR(1) or block-permuted aggressor signs, and reporting
both binary aggressor-sign and signed-volume autocorrelations across lags.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import polars as pl
from scipy.optimize import brentq
from scipy.stats import multivariate_normal, norm


@dataclass(frozen=True)
class FrozenEventSpine:
    """Immutable observed timestamps, trade quantities, and aggressor signs."""
    exchange_ts: np.ndarray   # int64 ns
    qty: np.ndarray           # float64 BTC
    obs_buy: np.ndarray       # bool (True => taker buy, i.e. ~is_buyer_maker)
    obs_buy_frac: float


def freeze_observed_spine(trades: pl.DataFrame) -> FrozenEventSpine:
    """Freeze observed timestamps, quantities, and empirical taker-buy fraction."""
    ts = trades["exchange_ts"].to_numpy().astype(np.int64, copy=True)
    qty = trades["qty"].to_numpy().astype(np.float64, copy=True)
    obs_buy = (~trades["is_buyer_maker"].to_numpy()).astype(bool, copy=True)
    return FrozenEventSpine(
        exchange_ts=ts,
        qty=qty,
        obs_buy=obs_buy,
        obs_buy_frac=float(np.mean(obs_buy)),
    )


def calibrate_latent_ar1(target_sign_corr: float, p_buy: float) -> float:
    """Invert bivariate normal orthant probability to find latent AR(1) rho_lat
    that yields exact lag-1 binary sign autocorrelation `target_sign_corr`
    at marginal buy probability `p_buy`."""
    if abs(target_sign_corr) < 1e-12:
        return 0.0
    p0 = 1.0 - float(np.clip(p_buy, 1e-4, 1.0 - 1e-4))
    z0 = float(norm.ppf(p0))
    denom = p0 * (1.0 - p0)

    def _sign_corr(rho_lat: float) -> float:
        cov = [[1.0, rho_lat], [rho_lat, 1.0]]
        p00 = float(multivariate_normal.cdf([z0, z0], mean=[0.0, 0.0], cov=cov))
        return (p00 - p0 * p0) / denom - target_sign_corr

    return float(brentq(_sign_corr, -0.999, 0.999, xtol=1e-6))


def generate_ar1_signs(n: int, target_sign_corr: float, p_buy: float, seed: int) -> tuple[np.ndarray, float]:
    """Generate stationary thresholded Gaussian AR(1) taker-buy booleans."""
    rho_lat = calibrate_latent_ar1(target_sign_corr, p_buy)
    z0 = float(norm.ppf(1.0 - np.clip(p_buy, 1e-4, 1.0 - 1e-4)))
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(n)
    u = np.empty(n, dtype=np.float64)
    u[0] = eps[0]
    scale = float(np.sqrt(max(0.0, 1.0 - rho_lat * rho_lat)))
    for t in range(1, n):
        u[t] = rho_lat * u[t - 1] + scale * eps[t]
    return (u > z0), rho_lat


def generate_block_permuted_signs(obs_buy: np.ndarray, block_len: int, seed: int) -> np.ndarray:
    """Block-permuted sign null: preserves local block counts while breaking cross-block persistence."""
    rng = np.random.default_rng(seed)
    n = len(obs_buy)
    out = obs_buy.copy()
    for start in range(0, n, block_len):
        end = min(start + block_len, n)
        out[start:end] = rng.permutation(out[start:end])
    return out


def compute_autocorr_diagnostics(taker_buy: np.ndarray, qty: np.ndarray,
                                 lags: tuple[int, ...] = (1, 5, 10, 20, 50)) -> dict[str, float]:
    """Report realized aggressor-sign and signed-volume autocorrelations across lags."""
    s = np.where(taker_buy, 1.0, -1.0)
    y = s * qty
    out: dict[str, float] = {"buy_frac": float(np.mean(taker_buy))}
    for lag in lags:
        if len(s) > lag + 2:
            out[f"sign_acf_{lag}"] = float(np.corrcoef(s[:-lag], s[lag:])[0, 1])
            out[f"svol_acf_{lag}"] = float(np.corrcoef(y[:-lag], y[lag:])[0, 1])
        else:
            out[f"sign_acf_{lag}"] = 0.0
            out[f"svol_acf_{lag}"] = 0.0
    return out


# ---------------------------------------------------------------------------
# Bivariate Signed Hawkes Process (Event-Arrival Clustering Robustness)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BivariateHawkesConfig:
    """Bivariate exponential Hawkes intensity parameters for taker-buy (+) and taker-sell (-).

    Stationary stability requires spectral radius rho(A / beta) < 1, where
    A = [[alpha_same, alpha_cross], [alpha_cross, alpha_same]].
    """
    mean_rate_hz: float           # target total arrival rate (events/sec)
    p_buy: float = 0.50           # stationary taker-buy fraction
    branching_self: float = 0.45  # alpha_same / beta (same-side self-excitation)
    branching_cross: float = 0.15 # alpha_cross / beta (cross-side contagion)
    beta_hz: float = 20.0         # exponential decay rate (1/sec, 50ms half-scale)
    max_spectral_radius: float = 0.95


def check_hawkes_stability(cfg: BivariateHawkesConfig) -> tuple[float, np.ndarray]:
    """Verify spectral radius rho(A / beta) < 1 and solve stationary baseline mu."""
    if cfg.beta_hz <= 0.0:
        raise ValueError("beta_hz must be strictly positive.")
    if cfg.branching_self < 0.0 or cfg.branching_cross < 0.0:
        raise ValueError("Branching ratios must be non-negative.")

    # Excitation matrix divided by beta: G = A / beta
    G = np.array([
        [cfg.branching_self, cfg.branching_cross],
        [cfg.branching_cross, cfg.branching_self],
    ], dtype=np.float64)
    eigvals = np.linalg.eigvals(G)
    spec_radius = float(np.max(np.abs(eigvals)))
    if spec_radius >= cfg.max_spectral_radius:
        raise ValueError(
            f"Unstable or near-critical Hawkes branching matrix: spectral radius {spec_radius:.4f} >= {cfg.max_spectral_radius}"
        )

    # Stationary mean rate vector Lambda = (I - G)^{-1} mu  =>  mu = (I - G) Lambda
    lam_vec = np.array([
        cfg.mean_rate_hz * cfg.p_buy,
        cfg.mean_rate_hz * (1.0 - cfg.p_buy),
    ], dtype=np.float64)
    mu_vec = (np.eye(2) - G) @ lam_vec
    if np.any(mu_vec <= 0.0):
        raise ValueError(f"Non-positive baseline intensity mu={mu_vec}; reduce branching ratios.")
    return spec_radius, mu_vec


def generate_bivariate_hawkes_stream(
    n_events: int,
    start_ts_ns: int,
    qty_pool: np.ndarray,
    cfg: BivariateHawkesConfig,
    seed: int = 42,
) -> tuple[FrozenEventSpine, dict[str, float]]:
    """Simulate a stationary bivariate signed Hawkes process via exact Ogata thinning.

    Returns a FrozenEventSpine (timestamps in int64 ns, resampled quantities from
    qty_pool, and binary taker_buy flags) alongside arrival-clustering diagnostics.
    """
    spec_radius, mu_vec = check_hawkes_stability(cfg)
    alpha_same = cfg.branching_self * cfg.beta_hz
    alpha_cross = cfg.branching_cross * cfg.beta_hz
    beta = cfg.beta_hz

    rng = np.random.default_rng(seed)
    ts_sec = np.empty(n_events, dtype=np.float64)
    taker_buy = np.empty(n_events, dtype=bool)

    # Decaying excitation sums S_plus, S_minus (contribution of past + and - jumps)
    t = 0.0
    s_plus = 0.0
    s_minus = 0.0

    for k in range(n_events):
        while True:
            # Current upper bound on total intensity (monotonically non-increasing between jumps)
            lam_p = mu_vec[0] + alpha_same * s_plus + alpha_cross * s_minus
            lam_m = mu_vec[1] + alpha_cross * s_plus + alpha_same * s_minus
            lam_bar = lam_p + lam_m

            dt = float(rng.exponential(1.0 / lam_bar))
            t += dt
            decay = float(np.exp(-beta * dt))
            s_plus *= decay
            s_minus *= decay

            lam_p_cand = mu_vec[0] + alpha_same * s_plus + alpha_cross * s_minus
            lam_m_cand = mu_vec[1] + alpha_cross * s_plus + alpha_same * s_minus
            lam_tot = lam_p_cand + lam_m_cand

            u = float(rng.uniform(0.0, lam_bar))
            if u <= lam_tot:
                is_buy = (u <= lam_p_cand)
                ts_sec[k] = t
                taker_buy[k] = is_buy
                if is_buy:
                    s_plus += 1.0
                else:
                    s_minus += 1.0
                break

    ts_ns = start_ts_ns + np.round(ts_sec * 1_000_000_000.0).astype(np.int64)
    # Enforce strict monotonic non-decreasing nanosecond timestamps
    ts_ns = np.maximum.accumulate(ts_ns)
    sampled_qty = rng.choice(qty_pool, size=n_events, replace=True).astype(np.float64)

    dts = np.diff(ts_sec)
    cv_dt = float(np.std(dts) / max(np.mean(dts), 1e-12)) if len(dts) > 2 else 1.0
    dt_acf1 = float(np.corrcoef(dts[:-1], dts[1:])[0, 1]) if len(dts) > 4 else 0.0
    acf_diag = compute_autocorr_diagnostics(taker_buy, sampled_qty)
    diag = {
        "spectral_radius": spec_radius,
        "realized_rate_hz": float(n_events / max(ts_sec[-1], 1e-9)),
        "interarrival_cv": cv_dt,
        "interarrival_acf1": dt_acf1,
        **acf_diag,
    }
    spine = FrozenEventSpine(
        exchange_ts=ts_ns,
        qty=sampled_qty,
        obs_buy=taker_buy,
        obs_buy_frac=float(np.mean(taker_buy)),
    )
    return spine, diag
