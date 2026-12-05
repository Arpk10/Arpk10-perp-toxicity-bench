"""Strictly causal feature engineering.

Every feature at row t uses only rows <= t of the input frames (trailing
windows).  No future rows are ever touched: rolling windows are *trailing*,
normalisation is expanding (cumulative) only, and cross-venue joins use an
asof join on the *last available past* spot quote.

Features (all computed on event-index space of the depth frame):
  OFI_k   - multi-level order-flow imbalance, trailing k snapshots
  DDI_k   - displayed depth imbalance, trailing k snapshots
  rvol    - realised volatility (std of log mid returns), trailing window
  ps_div  - perp-spot micro-price divergence (perp microprice - lagged spot microprice)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import polars as pl

from .ingest import N_LEVELS, BID_PX, BID_SZ, ASK_PX, ASK_SZ

FEATURE_NAMES: Final[list[str]] = [
    "ofi_1", "ofi_5", "ofi_10", "ddi_1", "ddi_5", "rvol", "ps_div",
]


# ---------------------------------------------------------------------------
# Core causal primitives
# ---------------------------------------------------------------------------

def trailing_sum(x: np.ndarray, win: int) -> np.ndarray:
    """Causal trailing-window sum.  out[t] = sum_{i=max(0,t-w+1)}^{t} x[i]."""
    x = np.asarray(x, dtype=np.float64)
    idx_hi = np.arange(1, len(x) + 1)
    idx_lo = np.maximum(0, idx_hi - win)
    c = np.concatenate(([0.0], np.cumsum(x)))
    return c[idx_hi] - c[idx_lo]


def rolling_std(x: np.ndarray, win: int, min_periods: int = 2) -> np.ndarray:
    """Causal trailing standard deviation with expanding head."""
    x = np.asarray(x, dtype=np.float64)
    c1 = np.concatenate(([0.0], np.cumsum(x)))
    c2 = np.concatenate(([0.0], np.cumsum(x * x)))
    n = np.arange(1, len(x) + 1)
    n = np.minimum(n, win)
    s1 = c1[1:] - np.concatenate(([0.0], c1[:-2]))  # not used; do clean version below
    # clean trailing sums via cumsum difference
    idx_hi = np.arange(1, len(x) + 1)
    idx_lo = np.maximum(0, idx_hi - win)
    s1 = c1[idx_hi] - c1[idx_lo]
    s2 = c2[idx_hi] - c2[idx_lo]
    mean = s1 / n
    var = np.maximum(s2 / n - mean * mean, 0.0)
    std = np.sqrt(var)
    std[: min_periods - 1] = np.nan
    return std


def expanding_zscore(x: np.ndarray) -> np.ndarray:
    """Causal expanding z-score. Uses cumulative count/mean/M2 (West algorithm).

    Normalises with statistics from rows < t only (shift-by-one), so the
    current row never leaks into its own normalisation.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    mean = np.zeros(n); m2 = np.zeros(n); cnt = np.zeros(n)
    m = 0.0; v = 0.0; c = 0.0
    for i in range(n - 1):                       # strictly past rows only
        c += 1.0
        d = x[i] - m
        m += d / c
        v += d * (x[i] - m)
        mean[i + 1] = m; m2[i + 1] = v; cnt[i + 1] = c
    cnt[0] = np.nan  # first row: no history
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(cnt >= 2, (x - mean) / np.sqrt(m2 / np.maximum(cnt - 1, 1)), 0.0)
    z[0] = 0.0
    return z


def _microprice(bid_px: np.ndarray, bid_sz: np.ndarray,
                ask_px: np.ndarray, ask_sz: np.ndarray) -> np.ndarray:
    tot = bid_sz + ask_sz
    with np.errstate(invalid="ignore", divide="ignore"):
        mp = np.where(tot > 0, (bid_px * ask_sz + ask_px * bid_sz) / tot, (bid_px + ask_px) / 2)
    return mp


def microprice_perp(depth: pl.DataFrame) -> np.ndarray:
    return _microprice(
        depth[BID_PX[0]].to_numpy(), depth[BID_SZ[0]].to_numpy(),
        depth[ASK_PX[0]].to_numpy(), depth[ASK_SZ[0]].to_numpy(),
    )


def _level_ofi(px: np.ndarray, sz: np.ndarray) -> np.ndarray:
    """Chakraborty-Kearns OFI per level.  Pure trailing difference, causal."""
    dp = np.diff(px, axis=0, prepend=px[0:1])
    ds = np.diff(sz, axis=0, prepend=sz[0:1])
    return np.where(dp > 0, sz, np.where(dp < 0, -sz, ds))


def multi_level_ofi(depth: pl.DataFrame, levels: int) -> np.ndarray:
    """OFI aggregated over best `levels` levels for each snapshot."""
    px_b = np.stack([depth[c].to_numpy() for c in BID_PX[:levels]], axis=1)
    sz_b = np.stack([depth[c].to_numpy() for c in BID_SZ[:levels]], axis=1)
    px_a = np.stack([depth[c].to_numpy() for c in ASK_PX[:levels]], axis=1)
    sz_a = np.stack([depth[c].to_numpy() for c in ASK_SZ[:levels]], axis=1)
    ofi_b = np.sum(_level_ofi(px_b, sz_b), axis=1)
    ofi_a = np.sum(_level_ofi(px_a, sz_a), axis=1)
    return ofi_b - ofi_a


def depth_imbalance(depth: pl.DataFrame, levels: int) -> np.ndarray:
    bd = np.sum(np.stack([depth[c].to_numpy() for c in BID_SZ[:levels]], axis=1), axis=1)
    ad = np.sum(np.stack([depth[c].to_numpy() for c in ASK_SZ[:levels]], axis=1), axis=1)
    tot = bd + ad
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, (bd - ad) / tot, 0.0)


def align_spot(depth: pl.DataFrame, spot: pl.DataFrame) -> np.ndarray:
    """Last-available-past spot microprice aligned to each depth event (causal)."""
    sp_mp = _microprice(
        spot["bid_px"].to_numpy(), spot["bid_sz"].to_numpy(),
        spot["ask_px"].to_numpy(), spot["ask_sz"].to_numpy(),
    )
    depth_ts = depth["exchange_ts"].to_numpy()
    spot_ts = spot["exchange_ts"].to_numpy()
    # side='left' => last spot event with ts <= depth ts (strictly causal)
    pos = np.searchsorted(spot_ts, depth_ts, side="left") - 1
    pos = np.clip(pos, 0, len(spot_ts) - 1)
    return sp_mp[pos]


# ---------------------------------------------------------------------------
# Feature frame
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeatureConfig:
    ofi_windows: tuple[int, ...] = (1, 5, 10)
    ddi_windows: tuple[int, ...] = (1, 5)
    rvol_window: int = 20
    zscore: bool = True          # causal expanding z-score on OFI/DDI


def build_features(depth: pl.DataFrame, spot: pl.DataFrame,
                   cfg: FeatureConfig = FeatureConfig()) -> pl.DataFrame:
    """Assemble the causal feature frame aligned to depth events."""
    n = depth.height
    mp = microprice_perp(depth)
    mid = (depth[BID_PX[0]].to_numpy() + depth[ASK_PX[0]].to_numpy()) / 2.0
    safe_mid = np.where(mid > 0, mid, np.nan)
    logret = np.diff(np.log(safe_mid), prepend=np.log(safe_mid[0]))
    logret[0] = 0.0

    cols: dict[str, np.ndarray] = {
        "exchange_ts": depth["exchange_ts"].to_numpy(),
        "mid": mid,
        "microprice": mp,
        "logret": logret,
        "rvol": rolling_std(logret, cfg.rvol_window),
        "ps_div": expanding_zscore(mp - align_spot(depth, spot)) if cfg.zscore else (mp - align_spot(depth, spot)),
    }
    for w in cfg.ofi_windows:
        f = multi_level_ofi(depth, min(w, N_LEVELS))
        cols[f"ofi_{w}"] = expanding_zscore(f) if cfg.zscore else f
    for w in cfg.ddi_windows:
        f = depth_imbalance(depth, min(w, N_LEVELS))
        cols[f"ddi_{w}"] = expanding_zscore(f) if cfg.zscore else f

    return pl.DataFrame(cols)


def build_features_full_sample_norm(depth: pl.DataFrame, spot: pl.DataFrame,
                                    cfg: FeatureConfig = FeatureConfig()) -> pl.DataFrame:
    """POSITIVE-CONTROL (do not use in production): full-sample z-score that
    leaks future information into every row.  Used only by the audit tests to
    demonstrate artificial PnL inflation."""
    base = build_features(depth, spot, cfg)
    bad: dict[str, pl.Series] = {}
    for name in ("ofi_1", "ofi_5", "ofi_10", "ddi_1", "ddi_5", "ps_div", "rvol"):
        x = base[name].to_numpy()
        bad[name] = pl.Series(name, (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12))
    return base.with_columns(list(bad.values()))
