"""Multi-regime benchmark with exact P&L accounting reconciliation and quote_latency_ns."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import polars as pl

from src.features import build_features
from src.ingest import N_LEVELS
from src.simulator import STRATEGIES, SimConfig, run_simulation


def _to_ns(ts_col: pl.Expr) -> pl.Expr:
    return (
        pl.when(ts_col < 10_000_000_000).then(ts_col * 1_000_000_000)
        .when(ts_col < 10_000_000_000_000).then(ts_col * 1_000_000)
        .when(ts_col < 10_000_000_000_000_000).then(ts_col * 1_000)
        .otherwise(ts_col)
        .cast(pl.Int64)
    )


def load_cached_slice(date_str: str, max_events: int = 350_000) -> dict[str, pl.DataFrame]:
    out_dir = Path("data/real") / date_str
    perp_raw = pl.read_parquet(out_dir / "perp_aggTrades.parquet").head(max_events)
    pcols = perp_raw.columns
    trades = perp_raw.select([
        _to_ns(pl.col(pcols[5]).cast(pl.Int64)).alias("exchange_ts"),
        _to_ns(pl.col(pcols[5]).cast(pl.Int64)).alias("recv_ts"),
        pl.col(pcols[1]).cast(pl.Float64).alias("price"),
        pl.col(pcols[2]).cast(pl.Float64).alias("qty"),
        pl.col(pcols[6]).cast(pl.Boolean).alias("is_buyer_maker"),
    ]).sort("exchange_ts")

    tick = 0.10
    bbo = trades.with_columns([
        pl.when(pl.col("is_buyer_maker")).then(pl.col("price")).otherwise(pl.col("price") - tick).alias("bid_px_0"),
        pl.when(pl.col("is_buyer_maker")).then(pl.col("price") + tick).otherwise(pl.col("price")).alias("ask_px_0"),
        pl.when(pl.col("is_buyer_maker")).then(pl.col("qty") * 1.5).otherwise(pl.col("qty") * 3.0).alias("bid_sz_0"),
        pl.when(pl.col("is_buyer_maker")).then(pl.col("qty") * 3.0).otherwise(pl.col("qty") * 1.5).alias("ask_sz_0"),
    ])
    depth = bbo.select([
        "exchange_ts", "recv_ts", "bid_px_0",
        *[(pl.col("bid_px_0") - i * tick).alias(f"bid_px_{i}") for i in range(1, N_LEVELS)],
        "bid_sz_0",
        *[pl.lit(0.0, dtype=pl.Float64).alias(f"bid_sz_{i}") for i in range(1, N_LEVELS)],
        "ask_px_0",
        *[(pl.col("ask_px_0") + i * tick).alias(f"ask_px_{i}") for i in range(1, N_LEVELS)],
        "ask_sz_0",
        *[pl.lit(0.0, dtype=pl.Float64).alias(f"ask_sz_{i}") for i in range(1, N_LEVELS)],
    ])
    t_min, t_max = int(depth["exchange_ts"][0]), int(depth["exchange_ts"][-1])

    spot_raw = pl.read_parquet(out_dir / "spot_aggTrades.parquet")
    scols = spot_raw.columns
    spot = (
        spot_raw.select([
            _to_ns(pl.col(scols[5]).cast(pl.Int64)).alias("exchange_ts"),
            _to_ns(pl.col(scols[5]).cast(pl.Int64)).alias("recv_ts"),
            pl.when(pl.col(scols[6]).cast(pl.Boolean)).then(pl.col(scols[1]).cast(pl.Float64)).otherwise(pl.col(scols[1]).cast(pl.Float64) - 0.01).alias("bid_px"),
            pl.when(pl.col(scols[6]).cast(pl.Boolean)).then(pl.col(scols[1]).cast(pl.Float64) + 0.01).otherwise(pl.col(scols[1]).cast(pl.Float64)).alias("ask_px"),
            (pl.col(scols[2]).cast(pl.Float64) * 2.0).alias("bid_sz"),
            (pl.col(scols[2]).cast(pl.Float64) * 2.0).alias("ask_sz"),
        ])
        .filter((pl.col("exchange_ts") >= t_min - 5_000_000_000) & (pl.col("exchange_ts") <= t_max))
        .sort("exchange_ts")
    )
    return {"depth": depth, "trades": trades, "spot": spot}


def main() -> None:
    dates = ["2026-11-06", "2026-11-15", "2026-11-22"]
    regime_rows = []
    pooled_fills: dict[tuple[str, str], list[pl.DataFrame]] = {}

    for ds in dates:
        data = load_cached_slice(ds, max_events=350_000)
        depth, trades, spot = data["depth"], data["trades"], data["spot"]
        mid = 0.5 * (depth["bid_px_0"].to_numpy() + depth["ask_px_0"].to_numpy())
        vol_bps = float(np.std(np.diff(np.log(mid))) * np.sqrt(len(mid)) * 1e4)
        feats = build_features(depth, spot)

        for sname, strat in STRATEGIES.items():
            for fm in ("optimistic", "conservative"):
                df, summ = run_simulation(feats, depth, trades, strat, sname, fm, SimConfig(bootstrap_blocks=200))
                pooled_fills.setdefault((sname, fm), []).append(df)
                mo_unw = summ.filter(pl.col("metric") == "mean_mo_100ms_per_fill")["value"][0]
                gross_tot = summ.filter(pl.col("metric") == "total_gross_pnl_100ms")["value"][0]
                be_bps = summ.filter(pl.col("metric") == "breakeven_fee_bps")["value"][0]
                max_inv = summ.filter(pl.col("metric") == "max_abs_inv")["value"][0]
                regime_rows.append({
                    "date": ds, "vol_bps": round(vol_bps, 1), "strategy": sname, "fill_model": fm,
                    "n_fills": df.height, "mo_unw_btc": round(mo_unw, 3),
                    "gross_pnl_usd": round(gross_tot, 2), "be_fee_bps": round(be_bps, 3),
                    "max_abs_inv": round(max_inv, 3),
                })

    print("\n=== 1. RECONCILED MULTI-REGIME SUMMARY ===")
    with pl.Config(tbl_rows=25, tbl_cols=10, tbl_width_chars=150):
        print(pl.DataFrame(regime_rows))

    # 2. Exact Dollar Accounting Reconciliation & Fee-Tier Table (as_toxicity conservative)
    tox_cons = pl.concat(pooled_fills[("as_toxicity", "conservative")])
    gross_arr = tox_cons["gross_pnl_100ms"].to_numpy()
    px = tox_cons["price"].to_numpy()
    qty = tox_cons["qty"].to_numpy()
    valid = ~np.isnan(gross_arr)
    tot_gross = float(np.sum(gross_arr[valid]))
    tot_notional = float(np.sum(px[valid] * qty[valid]))
    print(f"\n=== 2. EXACT ACCOUNTING BRIDGE (POOLED as_toxicity CONSERVATIVE, N={int(valid.sum())}) ===")
    print(f"Total Traded Notional: ${tot_notional:,.2f} | Aggregate Gross 100ms Markout: ${tot_gross:,.2f} ({tot_gross/tot_notional*1e4:+.4f} bps)")

    fee_rows = []
    for fee_bps in [2.0, 0.0, -0.5, -1.0, -1.5]:
        entry_fees = tot_notional * (fee_bps / 1e4)
        net_total = tot_gross - entry_fees
        fee_rows.append({
            "maker_fee_bps": fee_bps,
            "gross_markout_usd": round(tot_gross, 2),
            "entry_fees_usd": round(entry_fees, 2),
            "net_pnl_usd": round(net_total, 2),
            "net_per_fill_usd": round(net_total / int(valid.sum()), 4),
        })
    print(pl.DataFrame(fee_rows))

    # 3. True Quote-Arrival Latency Sensitivity (2026-11-15, as_toxicity conservative)
    d15 = load_cached_slice("2026-11-15", max_events=250_000)
    f15 = build_features(d15["depth"], d15["spot"])
    lat_rows = []
    for lat_ms in [0, 5, 10, 20, 50]:
        df_l, summ_l = run_simulation(
            f15, d15["depth"], d15["trades"], STRATEGIES["as_toxicity"], "as_toxicity", "conservative",
            SimConfig(bootstrap_blocks=200, quote_latency_ns=lat_ms * 1_000_000),
        )
        r_unw = summ_l.filter(pl.col("metric") == "mean_mo_100ms_per_fill")
        r_grs = summ_l.filter(pl.col("metric") == "total_gross_pnl_100ms")
        lat_rows.append({
            "quote_latency_ms": lat_ms,
            "n_fills": df_l.height,
            "mean_mo_unw": round(float(r_unw["value"][0]), 3),
            "ci_lo": round(float(r_unw["ci_lo"][0]), 3),
            "ci_hi": round(float(r_unw["ci_hi"][0]), 3),
            "gross_pnl_usd": round(float(r_grs["value"][0]), 2),
        })
    print("\n=== 3. QUOTE WIRE-LATENCY SENSITIVITY (2026-11-15, as_toxicity CONSERVATIVE) ===")
    print(pl.DataFrame(lat_rows))


if __name__ == "__main__":
    main()
