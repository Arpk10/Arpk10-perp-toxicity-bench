"""Run perp-toxicity-bench on genuine 200-level Bybit Linear L2 order-book
snapshots & deltas (2026-11-15 BTCUSDT) with full causal invariance audit."""

from __future__ import annotations

import numpy as np
import polars as pl

from src.features import build_features, multi_level_ofi
from src.l2_bybit import fetch_bybit_l2_slice
from src.provenance_audit import (
    check_decision_invariance,
    check_feature_invariance,
    positive_control_unlagged_spot,
)
from src.simulator import STRATEGIES, SimConfig, run_simulation


def main() -> None:
    date_str = "2026-11-15"
    print(f"Loading genuine L2 order-book + trade streams for Bybit BTCUSDT ({date_str})...")
    data = fetch_bybit_l2_slice(date_str=date_str, max_updates=120_000)
    depth, trades, spot = data["depth"], data["trades"], data["spot"]
    span_min = (depth["exchange_ts"][-1] - depth["exchange_ts"][0]) / 60e9
    print(f"Loaded {depth.height:,} L2 book states, {trades.height:,} perp trades, {spot.height:,} spot prints ({span_min:.1f} min)")

    # Verify genuine multi-level L2 depth across levels 0..9
    ofi1 = multi_level_ofi(depth, 1)
    ofi5 = multi_level_ofi(depth, 5)
    ofi10 = multi_level_ofi(depth, 10)
    print(f"Corr(OFI_1, OFI_5)={np.corrcoef(ofi1, ofi5)[0,1]:.4f} | Corr(OFI_1, OFI_10)={np.corrcoef(ofi1, ofi10)[0,1]:.4f}")
    print(f"Mean Displayed Top-of-Book Size: Bid0={depth['bid_sz_0'].mean():.3f} BTC, Ask0={depth['ask_sz_0'].mean():.3f} BTC | Top-10 Bid Depth={sum(depth[f'bid_sz_{i}'].mean() for i in range(10)):.2f} BTC")

    feats = build_features(depth, spot)
    t0 = int(depth["exchange_ts"][depth.height // 2])
    f_inv = check_feature_invariance(depth, spot, t0)
    d_inv = check_decision_invariance(feats, depth, trades, t0)
    leak_chk = positive_control_unlagged_spot(depth, spot, trades, t0)
    print(f"Causal Invariance -> features_ok={f_inv.passed}, decisions_ok={d_inv.passed}")
    print(f"Positive Control (unlagged spot leak) -> {leak_chk}")

    rows = []
    for sname, strat in STRATEGIES.items():
        for fm in ("optimistic", "conservative"):
            df_f, summ = run_simulation(feats, depth, trades, strat, sname, fm, SimConfig(bootstrap_blocks=200))
            if summ.is_empty():
                continue
            r_unw = summ.filter(pl.col("metric") == "mean_mo_100ms_per_fill")
            r_grs = summ.filter(pl.col("metric") == "total_gross_pnl_100ms")
            r_be = summ.filter(pl.col("metric") == "breakeven_fee_bps")
            r_inv = summ.filter(pl.col("metric") == "max_abs_inv")
            rows.append({
                "strategy": sname,
                "fill_model": fm,
                "n_fills": df_f.height,
                "mo_unw_btc": round(float(r_unw["value"][0]), 3),
                "ci_lo": round(float(r_unw["ci_lo"][0]), 3),
                "ci_hi": round(float(r_unw["ci_hi"][0]), 3),
                "gross_pnl_usd": round(float(r_grs["value"][0]), 2),
                "be_fee_bps": round(float(r_be["value"][0]), 3),
                "max_abs_inv": round(float(r_inv["value"][0]), 3),
            })

    print("\n=== TRUE L2 ORDER-BOOK BENCHMARK (BYBIT 200-LEVEL L2, 2026-11-15) ===")
    with pl.Config(tbl_rows=20, tbl_cols=10, tbl_width_chars=150):
        print(pl.DataFrame(rows))


if __name__ == "__main__":
    main()
