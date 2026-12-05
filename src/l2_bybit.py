"""True L2 order-book snapshot & delta reconstructor for Bybit ob200 archives.

Replays JSONL records (`snapshot` and `delta`) from quote-saver.bycsi.com
to maintain an exact price-level limit order book and emit strict-schema
10-level DEPTH_SCHEMA frames alongside Bybit linear trades and spot BBO/trades.
"""

from __future__ import annotations

import gzip
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from .ingest import DEPTH_SCHEMA, N_LEVELS, SPOT_SCHEMA, TRADE_SCHEMA


class L2OrderBook:
    """Exact price-level L2 book supporting full snapshot resets and incremental deltas."""

    def __init__(self) -> None:
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}

    def apply_snapshot(self, bids: list[list[str]], asks: list[list[str]]) -> None:
        self.bids.clear()
        self.asks.clear()
        for px_s, sz_s in bids:
            sz = float(sz_s)
            if sz > 0.0:
                self.bids[float(px_s)] = sz
        for px_s, sz_s in asks:
            sz = float(sz_s)
            if sz > 0.0:
                self.asks[float(px_s)] = sz

    def apply_delta(self, bids: list[list[str]], asks: list[list[str]]) -> None:
        for px_s, sz_s in bids:
            px, sz = float(px_s), float(sz_s)
            if sz <= 0.0:
                self.bids.pop(px, None)
            else:
                self.bids[px] = sz
        for px_s, sz_s in asks:
            px, sz = float(px_s), float(sz_s)
            if sz <= 0.0:
                self.asks.pop(px, None)
            else:
                self.asks[px] = sz

    def top_n(self, n: int = N_LEVELS) -> tuple[list[float], list[float], list[float], list[float]] | None:
        if not self.bids or not self.asks:
            return None
        sb = sorted(self.bids.items(), key=lambda kv: kv[0], reverse=True)[:n]
        sa = sorted(self.asks.items(), key=lambda kv: kv[0])[:n]
        if sb[0][0] >= sa[0][0]:
            return None  # crossed book guard
        b_px = [kv[0] for kv in sb] + [0.0] * (n - len(sb))
        b_sz = [kv[1] for kv in sb] + [0.0] * (n - len(sb))
        a_px = [kv[0] for kv in sa] + [0.0] * (n - len(sa))
        a_sz = [kv[1] for kv in sa] + [0.0] * (n - len(sa))
        return b_px, b_sz, a_px, a_sz


def parse_bybit_ob_lines(lines, max_updates: int = 150_000, latency_ns: int = 2_000_000) -> pl.DataFrame:
    """Replay JSONL lines of Bybit ob200 snapshots/deltas into DEPTH_SCHEMA."""
    book = L2OrderBook()
    has_snap = False
    rows: list[tuple] = []

    for raw_line in lines:
        if not raw_line:
            continue
        if isinstance(raw_line, bytes):
            raw_line = raw_line.decode("utf-8")
        msg = json.loads(raw_line)
        mtype = msg.get("type")
        data = msg.get("data", {})
        bids = data.get("b", [])
        asks = data.get("a", [])

        if mtype == "snapshot":
            book.apply_snapshot(bids, asks)
            has_snap = True
        elif mtype == "delta":
            if not has_snap:
                continue
            book.apply_delta(bids, asks)
        else:
            continue

        top = book.top_n(N_LEVELS)
        if top is None:
            continue

        # cts = matching engine create timestamp (ms); ts = push timestamp (ms)
        ex_ms = int(msg.get("cts") or msg.get("ts"))
        recv_ms = int(msg.get("ts") or ex_ms)
        ex_ns = ex_ms * 1_000_000
        recv_ns = max(recv_ms * 1_000_000, ex_ns + latency_ns)

        b_px, b_sz, a_px, a_sz = top
        rows.append((ex_ns, recv_ns, *b_px, *b_sz, *a_px, *a_sz))
        if len(rows) >= max_updates:
            break

    if not rows:
        raise RuntimeError("No valid L2 order-book updates parsed from stream.")

    cols = list(DEPTH_SCHEMA.keys())
    df = pl.DataFrame(rows, schema=cols, orient="row").sort("exchange_ts")
    assert df.schema == DEPTH_SCHEMA
    return df


def fetch_bybit_l2_slice(date_str: str = "2026-11-15", max_updates: int = 120_000) -> dict[str, pl.DataFrame]:
    """Download and cache real Bybit Linear L2 orderbook + Linear trades + Spot trades."""
    out_dir = Path("data/bybit_l2") / date_str
    out_dir.mkdir(parents=True, exist_ok=True)
    depth_p = out_dir / "depth_l2.parquet"
    trades_p = out_dir / "perp_trades.parquet"
    spot_p = out_dir / "spot_bbo.parquet"

    if depth_p.exists() and trades_p.exists() and spot_p.exists():
        return {
            "depth": pl.read_parquet(depth_p),
            "trades": pl.read_parquet(trades_p),
            "spot": pl.read_parquet(spot_p),
        }

    # 1. Stream-download Bybit ob200 ZIP and parse first `max_updates` L2 book states
    ob_url = f"https://quote-saver.bycsi.com/orderbook/linear/BTCUSDT/{date_str}_BTCUSDT_ob200.data.zip"
    zip_cache = out_dir / f"{date_str}_BTCUSDT_ob200.data.zip"
    if not zip_cache.exists():
        print(f"[fetch] {ob_url} (streaming full day L2 archive once)...")
        req = urllib.request.Request(ob_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as resp, open(zip_cache, "wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)

    with zipfile.ZipFile(zip_cache) as zf:
        data_name = zf.namelist()[0]
        with zf.open(data_name) as f:
            depth = parse_bybit_ob_lines(f, max_updates=max_updates)

    t_min, t_max = int(depth["exchange_ts"][0]), int(depth["exchange_ts"][-1])
    depth.write_parquet(depth_p)

    # 2. Fetch Bybit Linear Perpetual trades (public.bybit.com/trading/BTCUSDT/)
    tr_url = f"https://public.bybit.com/trading/BTCUSDT/BTCUSDT{date_str}.csv.gz"
    print(f"[fetch] {tr_url}")
    req_tr = urllib.request.Request(tr_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req_tr, timeout=120) as r:
        tr_df = pl.read_csv(io.BytesIO(gzip.decompress(r.read())))

    # Columns: timestamp (seconds float), symbol, side ('Buy'/'Sell'), size, price, tickDirection, trdMatchID, grossValue, homeNotional, foreignNotional
    trades = (
        tr_df.select([
            (pl.col("timestamp").cast(pl.Float64) * 1_000_000_000).round(0).cast(pl.Int64).alias("exchange_ts"),
            ((pl.col("timestamp").cast(pl.Float64) * 1_000_000_000).round(0).cast(pl.Int64) + 2_000_000).alias("recv_ts"),
            pl.col("price").cast(pl.Float64).alias("price"),
            pl.col("size").cast(pl.Float64).alias("qty"),
            (pl.col("side") == "Sell").alias("is_buyer_maker"),  # Sell aggressor => buyer was maker
        ])
        .filter((pl.col("exchange_ts") >= t_min) & (pl.col("exchange_ts") <= t_max))
        .sort("exchange_ts")
    )
    assert trades.schema == TRADE_SCHEMA
    trades.write_parquet(trades_p)

    # 3. Fetch Bybit Spot trades for cross-venue micro-price basis
    sp_url = f"https://public.bybit.com/spot/BTCUSDT/BTCUSDT_{date_str}.csv.gz"
    print(f"[fetch] {sp_url}")
    req_sp = urllib.request.Request(sp_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req_sp, timeout=120) as r:
        sp_df = pl.read_csv(io.BytesIO(gzip.decompress(r.read())))

    scols = sp_df.columns
    # Bybit spot CSV columns: id, timestamp (ms), price, volume, side ('buy'/'sell')
    ts_s = pl.col("timestamp").cast(pl.Int64)
    ts_ns = pl.when(ts_s < 10_000_000_000_000).then(ts_s * 1_000_000).otherwise(ts_s * 1_000)
    is_sell = pl.col("side").str.to_lowercase() == "sell"
    spot = (
        sp_df.select([
            ts_ns.alias("exchange_ts"),
            (ts_ns + 5_000_000).alias("recv_ts"),
            pl.when(is_sell).then(pl.col("price").cast(pl.Float64)).otherwise(pl.col("price").cast(pl.Float64) - 0.01).alias("bid_px"),
            pl.when(is_sell).then(pl.col("price").cast(pl.Float64) + 0.01).otherwise(pl.col("price").cast(pl.Float64)).alias("ask_px"),
            pl.col("volume").cast(pl.Float64).alias("bid_sz"),
            pl.col("volume").cast(pl.Float64).alias("ask_sz"),
        ])
        .filter((pl.col("exchange_ts") >= t_min - 5_000_000_000) & (pl.col("exchange_ts") <= t_max))
        .sort("exchange_ts")
    )
    assert spot.schema == SPOT_SCHEMA
    spot.write_parquet(spot_p)

    return {"depth": depth, "trades": trades, "spot": spot}
