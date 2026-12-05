"""Ingestion of Binance BTCUSDT Perpetual Futures L2 depth updates and aggTrades.

Provides:
  * strict-schema loaders for CSV/Parquet exports in Binance format,
  * a deterministic synthetic tick generator (--synthetic) so that pytest
    and end-to-end runs execute fully offline,
  * clock-synchronisation utilities (exchange_ts vs recv_ts).

All timestamps are int64 nanoseconds (UTC).  The pipeline is deliberately
pure: loaders return immutable Polars DataFrames and perform no mutation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl

N_LEVELS: Final[int] = 10

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

DEPTH_SCHEMA: Final[pl.Schema] = pl.Schema({
    "exchange_ts": pl.Int64,          # event time at the matching engine (ns)
    "recv_ts": pl.Int64,              # local receipt time (ns)
    **{f"bid_px_{i}": pl.Float64 for i in range(N_LEVELS)},
    **{f"bid_sz_{i}": pl.Float64 for i in range(N_LEVELS)},
    **{f"ask_px_{i}": pl.Float64 for i in range(N_LEVELS)},
    **{f"ask_sz_{i}": pl.Float64 for i in range(N_LEVELS)},
})

TRADE_SCHEMA: Final[pl.Schema] = pl.Schema({
    "exchange_ts": pl.Int64,
    "recv_ts": pl.Int64,
    "price": pl.Float64,
    "qty": pl.Float64,
    "is_buyer_maker": pl.Boolean,     # True => aggressor was a SELLER (taker sell)
})

SPOT_SCHEMA: Final[pl.Schema] = pl.Schema({      # perp-spot micro-price divergence
    "exchange_ts": pl.Int64,
    "recv_ts": pl.Int64,
    "bid_px": pl.Float64,
    "ask_px": pl.Float64,
    "bid_sz": pl.Float64,
    "ask_sz": pl.Float64,
})

BID_PX: Final[list[str]] = [f"bid_px_{i}" for i in range(N_LEVELS)]
ASK_PX: Final[list[str]] = [f"ask_px_{i}" for i in range(N_LEVELS)]
BID_SZ: Final[list[str]] = [f"bid_sz_{i}" for i in range(N_LEVELS)]
ASK_SZ: Final[list[str]] = [f"ask_sz_{i}" for i in range(N_LEVELS)]


def _validate(df: pl.DataFrame, schema: pl.Schema, name: str) -> pl.DataFrame:
    if df.schema != schema:
        raise ValueError(f"{name}: schema mismatch, got {df.schema}")
    if df.is_empty():
        raise ValueError(f"{name}: empty frame")
    return df


def load_depth(path: str | Path) -> pl.DataFrame:
    """Load L2 depth updates (one snapshot per row, 10 levels)."""
    p = Path(path)
    df = pl.read_parquet(p) if p.suffix == ".parquet" else pl.read_csv(p)
    return _validate(df.sort("exchange_ts"), DEPTH_SCHEMA, "depth")


def load_trades(path: str | Path) -> pl.DataFrame:
    p = Path(path)
    df = pl.read_parquet(p) if p.suffix == ".parquet" else pl.read_csv(p)
    return _validate(df.sort("exchange_ts"), TRADE_SCHEMA, "trades")


def load_spot(path: str | Path) -> pl.DataFrame:
    p = Path(path)
    df = pl.read_parquet(p) if p.suffix == ".parquet" else pl.read_csv(p)
    return _validate(df.sort("exchange_ts"), SPOT_SCHEMA, "spot")


# ---------------------------------------------------------------------------
# Synthetic generator (offline fallback)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SynthConfig:
    n_events: int = 60_000
    seed: int = 7
    dt_ns: int = 250_000_000               # 250 ms between depth snapshots
    s0: float = 100_000.0                  # BTCUSDT mid reference
    vol_ann: float = 0.60                  # ~60% annualised
    half_spread: float = 0.5               # dollars
    depth_lam: float = 8.0                 # mean top-of-book size (BTC)
    trade_rate: float = 4.0                # trades per second
    spot_lag_ns: int = 15_000_000          # spot leads/lags perp by 15 ms


def generate_synthetic(cfg: SynthConfig = SynthConfig()) -> dict[str, pl.DataFrame]:
    """Deterministically synthesise a plausible BTCUSDT perp microstructure.

    Mid-price follows a discrete GBM with occasional liquidity shocks;
    queue sizes are mean-reverting; trades are Poisson with price impact.
    A spot series is generated with a small *lagged* cross-venue offset so
    that naive (unlagged) alignment is detectable by the audit module.
    """
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_events
    dt_s = cfg.dt_ns / 1e9
    sigma_evt = cfg.vol_ann / np.sqrt(365 * 24 * 3600 / dt_s)

    base_ts = 1_700_000_000_000_000_000 + np.arange(n, dtype=np.int64) * cfg.dt_ns
    # recv_ts = exchange_ts + jitter (normal, clipped at 0)
    jitter = rng.integers(0, 3_000_000, size=n).astype(np.int64)

    # --- mid price: GBM + regime-switching vol bursts ----------------------
    ret = rng.normal(0.0, sigma_evt, size=n)
    burst = rng.random(n) < 0.02
    ret[burst] *= 4.0
    mid = cfg.s0 * np.exp(np.cumsum(ret))
    mid_round = np.round(mid / 0.1) * 0.1

    bid_px = np.empty((n, N_LEVELS)); ask_px = np.empty((n, N_LEVELS))
    bid_sz = np.empty((n, N_LEVELS)); ask_sz = np.empty((n, N_LEVELS))
    tick = 0.1
    for side, px_store, sz_store, sign in (
        ("bid", bid_px, bid_sz, -1.0), ("ask", ask_px, ask_sz, +1.0),
    ):
        levels = np.arange(1, N_LEVELS + 1, dtype=np.float64)
        px_store[:] = mid_round[:, None] + sign * levels * tick
        # AR(1) queue sizes with liquidity droughts
        ar = np.empty((n, N_LEVELS))
        ar[0] = cfg.depth_lam
        eps = rng.normal(0, 0.6, size=(n, N_LEVELS))
        drought = (rng.random((n, 1)) < 0.03).astype(np.float64)
        for i in range(1, n):
            ar[i] = 0.85 * ar[i - 1] + 0.15 * cfg.depth_lam + eps[i] - 3.0 * drought[i]
        sz_store[:] = np.clip(ar, 0.05, 40.0)

    depth = pl.DataFrame({
        "exchange_ts": base_ts,
        "recv_ts": base_ts + jitter,
        **{f"bid_px_{i}": bid_px[:, i] for i in range(N_LEVELS)},
        **{f"bid_sz_{i}": bid_sz[:, i] for i in range(N_LEVELS)},
        **{f"ask_px_{i}": ask_px[:, i] for i in range(N_LEVELS)},
        **{f"ask_sz_{i}": ask_sz[:, i] for i in range(N_LEVELS)},
    })

    # --- aggTrades ----------------------------------------------------------
    n_tr = rng.poisson(cfg.trade_rate * dt_s * n)
    tr_ts_idx = np.sort(rng.integers(0, n, size=n_tr))
    tr_ts = base_ts[tr_ts_idx] + rng.integers(0, cfg.dt_ns, size=n_tr)
    impact = rng.normal(0, 1.5, size=n_tr)
    tr_px = np.round((mid[tr_ts_idx] + impact) / 0.1) * 0.1
    tr_qty = np.abs(rng.normal(0.15, 0.10, size=n_tr)) + 0.001
    is_buyer_maker = rng.random(n_tr) < 0.5       # taker sell => buyer is maker
    trades = pl.DataFrame({
        "exchange_ts": np.sort(tr_ts),
        "recv_ts": np.sort(tr_ts) + rng.integers(0, 3_000_000, size=n_tr),
        "price": tr_px, "qty": tr_qty, "is_buyer_maker": is_buyer_maker,
    })

    # --- spot top-of-book (lags perp by SynthConfig.spot_lag_ns) ------------
    lag_rows = min(n // 2, int(2.5 / dt_s)) if False else max(1, int(cfg.spot_lag_ns / cfg.dt_ns))
    spot_bid = np.roll(mid_round, -lag_rows)[:-lag_rows] - tick
    spot_ask = np.roll(mid_round, -lag_rows)[:-lag_rows] + tick
    spot_sz = np.abs(rng.normal(cfg.depth_lam, 2.0, size=len(spot_bid)))
    m = len(spot_bid)
    spot = pl.DataFrame({
        "exchange_ts": base_ts[:m],
        "recv_ts": base_ts[:m] + jitter[:m],
        "bid_px": spot_bid, "ask_px": spot_ask,
        "bid_sz": spot_sz, "ask_sz": np.abs(rng.normal(cfg.depth_lam, 2.0, size=m)),
    })
    return {"depth": depth, "trades": trades, "spot": spot}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="perp-toxicity-bench ingest")
    ap.add_argument("--synthetic", action="store_true", help="offline synthetic data")
    ap.add_argument("--out-dir", default="data/synth")
    ap.add_argument("--n-events", type=int, default=60_000)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        cfg = SynthConfig(n_events=args.n_events)
        for name, df in generate_synthetic(cfg).items():
            df.write_parquet(out / f"{name}.parquet")
        print(f"wrote synthetic data to {out} ({args.n_events} events)")
    else:
        raise SystemExit("provide --synthetic for offline runs, or use the library loaders")


if __name__ == "__main__":
    main()
