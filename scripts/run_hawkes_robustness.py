"""Robustness extension: Bivariate signed Hawkes event-arrival clustering
anchored on the cached 2026-11-15 Bybit L2 order-book spine."""

from __future__ import annotations

import numpy as np
import polars as pl

from src.features import build_features
from src.l2_bybit import fetch_bybit_l2_slice
from src.persistence_exp import (
    BivariateHawkesConfig,
    freeze_observed_spine,
    generate_bivariate_hawkes_stream,
)
from src.simulator import STRATEGIES, SimConfig, run_simulation


def main() -> None:
    data = fetch_bybit_l2_slice("2026-11-15", max_updates=40_000)
    depth_base, trades_base, spot = data["depth"], data["trades"], data["spot"]
    t_lo, t_hi = int(depth_base["exchange_ts"][0]), int(depth_base["exchange_ts"][-1])
    trades_win = trades_base.filter((pl.col("exchange_ts") >= t_lo) & (pl.col("exchange_ts") <= t_hi))
    obs_spine = freeze_observed_spine(trades_win)

    span_sec = max((t_hi - t_lo) / 1e9, 1.0)
    obs_rate_hz = len(obs_spine.exchange_ts) / span_sec
    n_sim = len(obs_spine.exchange_ts)
    print(f"Observed window={span_sec:.1f}s | Events={n_sim:,} | Mean Rate={obs_rate_hz:.1f} Hz | BuyFrac={obs_spine.obs_buy_frac:.4f}")

    regimes = [
        ("poisson_iid", BivariateHawkesConfig(mean_rate_hz=obs_rate_hz, p_buy=obs_spine.obs_buy_frac, branching_self=0.0, branching_cross=0.0, beta_hz=20.0)),
        ("hawkes_mod", BivariateHawkesConfig(mean_rate_hz=obs_rate_hz, p_buy=obs_spine.obs_buy_frac, branching_self=0.45, branching_cross=0.10, beta_hz=20.0)),
        ("hawkes_high", BivariateHawkesConfig(mean_rate_hz=obs_rate_hz, p_buy=obs_spine.obs_buy_frac, branching_self=0.70, branching_cross=0.10, beta_hz=20.0)),
    ]

    diag_rows = []
    sim_rows = []
    seeds = [101, 202, 303, 404]

    d_ts = depth_base["exchange_ts"].to_numpy()
    d_bid = depth_base["bid_px_0"].to_numpy()
    d_ask = depth_base["ask_px_0"].to_numpy()

    for rname, hcfg in regimes:
        for seed in seeds:
            h_spine, diag = generate_bivariate_hawkes_stream(n_sim, t_lo, obs_spine.qty, hcfg, seed=seed)
            clipped_ts = np.clip(h_spine.exchange_ts, t_lo, t_hi)
            px_idx = np.clip(np.searchsorted(d_ts, clipped_ts, side="right") - 1, 0, len(d_bid) - 1)
            tr_df = pl.DataFrame({
                "exchange_ts": clipped_ts,
                "recv_ts": clipped_ts,
                "price": np.where(h_spine.obs_buy, d_ask[px_idx] + 0.25, d_bid[px_idx] - 0.25),
                "qty": h_spine.qty,
                "is_buyer_maker": ~h_spine.obs_buy,
            }).sort("exchange_ts")

            if seed == seeds[0]:
                diag_rows.append({
                    "regime": rname,
                    "spec_radius": round(diag["spectral_radius"], 3),
                    "cv_dt": round(diag["interarrival_cv"], 3),
                    "dt_acf1": round(diag["interarrival_acf1"], 3),
                    "sign_acf1": round(diag["sign_acf_1"], 3),
                    "svol_acf1": round(diag["svol_acf_1"], 3),
                })

            feats = build_features(depth_base, spot)
            for sname in ("as_inventory", "as_toxicity"):
                df_f, summ = run_simulation(
                    feats, depth_base, tr_df, STRATEGIES[sname], sname, "conservative",
                    SimConfig(bootstrap_blocks=50),
                )
                mo100 = float(summ.filter(pl.col("metric") == "mean_mo_100ms_per_fill")["value"][0]) if summ.height else 0.0
                be_bps = float(summ.filter(pl.col("metric") == "breakeven_fee_bps")["value"][0]) if summ.height else 0.0
                rms_inv = float(summ.filter(pl.col("metric") == "rms_inv")["value"][0]) if summ.height else 0.0
                sim_rows.append({
                    "regime": rname, "strategy": sname, "seed": seed,
                    "fills": df_f.height, "mo_100ms": mo100, "be_bps": be_bps, "rms_inv": rms_inv,
                })

    print("\n=== 1. BIVARIATE SIGNED HAWKES CLUSTERING DIAGNOSTICS ===")
    print(pl.DataFrame(diag_rows))

    print("\n=== 2. EXECUTION QUALITY UNDER HAWKES ARRIVAL CLUSTERING (SEED MEANS) ===")
    summary = (
        pl.DataFrame(sim_rows)
        .group_by(["regime", "strategy"])
        .agg([
            pl.mean("fills").round(1).alias("mean_fills"),
            pl.mean("mo_100ms").round(3).alias("mo_100ms"),
            pl.mean("be_bps").round(3).alias("be_bps"),
            pl.mean("rms_inv").round(3).alias("rms_inv"),
        ])
        .sort(["regime", "strategy"])
    )
    print(summary)


if __name__ == "__main__":
    main()
