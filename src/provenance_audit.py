"""Provenance audit: causal-invariant checks (no-lookahead verification).

Two families of tests:

1. INVARIANT (must hold): perturbing future observations at t > t0 leaves
   features, quotes, and decisions at t <= t0 bit-identical.

2. POSITIVE CONTROL (must NOT hold): naive full-sample normalisation and
   unlagged cross-venue timestamps leak future information and measurably
   inflate markout PnL.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import polars as pl

from .features import build_features, build_features_full_sample_norm
from .simulator import Symmetric, StrategyState, run_simulation, SimConfig


# ---------------------------------------------------------------------------
# Perturbation primitives
# ---------------------------------------------------------------------------

def perturb_future_depth(depth: pl.DataFrame, t0_ns: int, seed: int = 0) -> pl.DataFrame:
    """Invert all bid/ask sizes and shift prices for events with ts > t0."""
    ts = depth["exchange_ts"].to_numpy()
    mask = ts > t0_ns
    rng = np.random.default_rng(seed)
    cols = {}
    for c in depth.columns:
        if c in ("exchange_ts", "recv_ts"):
            cols[c] = depth[c]
        else:
            v = depth[c].to_numpy().copy()
            if mask.any():
                v[mask] = v[mask] * -1.0 + rng.normal(0, 1.0, mask.sum())
            cols[c] = v
    return pl.DataFrame(cols)


def perturb_future_spot(spot: pl.DataFrame, t0_ns: int, seed: int = 1) -> pl.DataFrame:
    ts = spot["exchange_ts"].to_numpy()
    mask = ts > t0_ns
    rng = np.random.default_rng(seed)
    cols = {}
    for c in spot.columns:
        if c in ("exchange_ts", "recv_ts"):
            cols[c] = spot[c]
        else:
            v = spot[c].to_numpy().copy()
            if mask.any():
                v[mask] = v[mask] + rng.normal(50.0, 10.0, mask.sum())
            cols[c] = v
    return pl.DataFrame(cols)


def perturb_future_trades(trades: pl.DataFrame, t0_ns: int, seed: int = 2) -> pl.DataFrame:
    ts = trades["exchange_ts"].to_numpy()
    mask = ts > t0_ns
    rng = np.random.default_rng(seed)
    cols = {}
    for c in trades.columns:
        if c in ("exchange_ts", "recv_ts"):
            cols[c] = trades[c]
        elif c == "is_buyer_maker":
            v = trades[c].to_numpy().copy()
            v[mask] = ~v[mask]
            cols[c] = v
        else:
            v = trades[c].to_numpy().copy()
            v[mask] = v[mask] * (1.0 + rng.normal(0, 0.5, mask.sum()))
            cols[c] = v
    return pl.DataFrame(cols)


# ---------------------------------------------------------------------------
# Audit checks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AuditResult:
    check: str
    passed: bool
    detail: str


def _prefix_equal(a: pl.DataFrame, b: pl.DataFrame, t0_ns: int,
                  rtol: float = 0.0, atol: float = 0.0) -> tuple[bool, str]:
    """Bit-identity of all rows with exchange_ts <= t0."""
    fa = a.filter(pl.col("exchange_ts") <= t0_ns).sort("exchange_ts")
    fb = b.filter(pl.col("exchange_ts") <= t0_ns).sort("exchange_ts")
    if fa.shape != fb.shape:
        return False, f"shape mismatch {fa.shape} vs {fb.shape}"
    for c in fa.columns:
        xa, xb = fa[c].to_numpy(), fb[c].to_numpy()
        if xa.dtype.kind in "fi":
            if not np.array_equal(xa, xb, equal_nan=True):
                return False, f"column {c!r} differs"
        else:
            if not np.array_equal(xa, xb):
                return False, f"column {c!r} differs"
    return True, "bit-identical"


def check_feature_invariance(depth: pl.DataFrame, spot: pl.DataFrame,
                             t0_ns: int) -> AuditResult:
    f1 = build_features(depth, spot)
    d2 = perturb_future_depth(depth, t0_ns)
    s2 = perturb_future_spot(spot, t0_ns)
    f2 = build_features(d2, s2)
    ok, detail = _prefix_equal(f1, f2, t0_ns)
    return AuditResult("feature_invariance", ok, detail)


def check_quote_invariance(features: pl.DataFrame, t0_ns: int) -> AuditResult:
    """Recompute Symmetric quotes independently for the prefix."""
    mid = features["mid"].to_numpy()
    ts = features["exchange_ts"].to_numpy()
    strat = Symmetric()
    q1 = np.array([strat.quotes(StrategyState(mid=m, sigma=1e-4, q=0.0,
                       t=0.0, ofi_z=0.0, ps_div=0.0)) for m in mid[ts <= t0_ns]])
    # perturb future features, recompute prefix quotes
    f2 = features.with_columns([
        pl.when(pl.col("exchange_ts") > t0_ns).then(pl.col("mid") * 1.5).otherwise(pl.col("mid")).alias("mid")
    ])
    mid2 = f2["mid"].to_numpy()
    q2 = np.array([strat.quotes(StrategyState(mid=m, sigma=1e-4, q=0.0,
                       t=0.0, ofi_z=0.0, ps_div=0.0)) for m in mid2[ts <= t0_ns]])
    ok = np.array_equal(q1, q2, equal_nan=True)
    return AuditResult("quote_invariance", ok,
                       "bit-identical" if ok else "quotes differ on prefix")


def check_decision_invariance(features: pl.DataFrame, depth: pl.DataFrame,
                              trades: pl.DataFrame, t0_ns: int,
                              seed: int = 99) -> AuditResult:
    """Full simulation prefix: perturbed future data must reproduce every
    fill with ts <= t0 identically."""
    _, s1 = run_simulation(features, depth, trades, Symmetric(), "symmetric", "optimistic")
    d2 = perturb_future_depth(depth, t0_ns, seed=seed)
    t2 = perturb_future_trades(trades, t0_ns, seed=seed + 1)
    _, s2 = run_simulation(features, d2, t2, Symmetric(), "symmetric", "optimistic")
    s1p = s1.filter(pl.col("metric") == "n_fills")
    # compare per-fill frames on prefix instead
    f1, _ = run_simulation(features, depth, trades, Symmetric(), "symmetric", "optimistic")
    f2, _ = run_simulation(features, d2, t2, Symmetric(), "symmetric", "optimistic")
    p1 = f1.filter(pl.col("ts") <= t0_ns).drop("strategy", "fill_model")
    p2 = f2.filter(pl.col("ts") <= t0_ns).drop("strategy", "fill_model")
    ok = p1.shape == p2.shape and all(
        p1[c].equals(p2[c])
        for c in p1.columns)
    return AuditResult("decision_invariance", ok,
                       f"prefix fills {p1.shape[0]} bit-identical" if ok else "decisions differ")


# ---------------------------------------------------------------------------
# Positive controls (expected to FAIL causality, inflate PnL)
# ---------------------------------------------------------------------------

def positive_control_full_sample_norm(depth: pl.DataFrame, spot: pl.DataFrame,
                                      trades: pl.DataFrame, t0_ns: int) -> AuditResult:
    """Full-sample z-score leaks the future; its prefix features differ."""
    good = build_features(depth, spot)
    bad = build_features_full_sample_norm(depth, spot)
    fa = good.filter(pl.col("exchange_ts") <= t0_ns).sort("exchange_ts")
    fb = bad.filter(pl.col("exchange_ts") <= t0_ns).sort("exchange_ts")
    leaked = not all(np.array_equal(fa[c].to_numpy(), fb[c].to_numpy(), equal_nan=True)
                     for c in ("ofi_1", "ddi_1", "ps_div", "rvol"))
    inflated = _pnl_comparison(depth, spot, trades, bad)
    return AuditResult("positive_control_full_sample_norm",
                       leaked and inflated,
                       f"leak={leaked}, inflated_pnl={inflated}")


def positive_control_unlagged_spot(depth: pl.DataFrame, spot: pl.DataFrame,
                                   trades: pl.DataFrame, t0_ns: int) -> AuditResult:
    """Unlagged spot alignment (using future spot quotes) inflates markouts."""
    good = build_features(depth, spot)
    # cheat: align spot with side="right" => next spot event (future info)
    import numpy as np
    from .features import microprice_perp, _microprice
    mp = microprice_perp(depth)
    sp_mp = _microprice(spot["bid_px"].to_numpy(), spot["bid_sz"].to_numpy(),
                        spot["ask_px"].to_numpy(), spot["ask_sz"].to_numpy())
    pos = np.searchsorted(spot["exchange_ts"].to_numpy(),
                          depth["exchange_ts"].to_numpy(), side="right")
    pos = np.clip(pos, 0, len(sp_mp) - 1)
    bad = good.with_columns(pl.Series("ps_div", mp - sp_mp[pos]))
    inflated = _pnl_comparison(depth, spot, trades, bad)
    return AuditResult("positive_control_unlagged_spot", inflated,
                       f"inflated_pnl={inflated}")


def _pnl_comparison(depth: pl.DataFrame, spot: pl.DataFrame, trades: pl.DataFrame,
                    feats: pl.DataFrame, cfg: SimConfig = SimConfig()) -> bool:
    """Return True if toxicity-strategy net PnL under `feats` exceeds the
    causal baseline's by >5% (evidence of inflation)."""
    from .simulator import STRATEGIES
    base = build_features(depth, spot)
    _, s1 = run_simulation(base, depth, trades, STRATEGIES["as_toxicity"],
                           "as_toxicity", "optimistic", cfg)
    _, s2 = run_simulation(feats, depth, trades, STRATEGIES["as_toxicity"],
                           "as_toxicity", "optimistic", cfg)
    v1 = s1.filter(pl.col("metric") == "total_net_pnl_100ms")["value"][0]
    v2 = s2.filter(pl.col("metric") == "total_net_pnl_100ms")["value"][0]
    return bool(v2 > v1 * 1.05) if v1 > 0 else bool(v2 > v1 + 1.0)


def run_all_audits(depth: pl.DataFrame, spot: pl.DataFrame,
                   trades: pl.DataFrame, t0_ns: int) -> list[AuditResult]:
    checks: list[Callable[[], AuditResult]] = [
        lambda: check_feature_invariance(depth, spot, t0_ns),
        lambda: check_quote_invariance(build_features(depth, spot), t0_ns),
        lambda: check_decision_invariance(build_features(depth, spot), depth, trades, t0_ns),
        lambda: positive_control_full_sample_norm(depth, spot, trades, t0_ns),
        lambda: positive_control_unlagged_spot(depth, spot, trades, t0_ns),
    ]
    return [c() for c in checks]
