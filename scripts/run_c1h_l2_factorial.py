"""12-cell exogenous persistence x endogenous liquidity-response factorial experiment
anchored on genuine Bybit 200-level L2 order-book and trade streams (2026-11-15)."""

from __future__ import annotations

import numpy as np
import polars as pl

from src.features import build_features
from src.ingest import N_LEVELS
from src.l2_bybit import fetch_bybit_l2_slice
from src.persistence_exp import (
    compute_autocorr_diagnostics,
    freeze_observed_spine,
    generate_ar1_signs,
    generate_block_permuted_signs,
)
from src.simulator import STRATEGIES, SimConfig, run_simulation


def apply_l2_endogenous_response(
    depth_base: pl.DataFrame,
    trades_base: pl.DataFrame,
    taker_buy: np.ndarray,
    beta_q: float,
    beta_w: float,
    tick: float = 0.50,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Perturb genuine L2 depth sizes (beta_q) and top-of-book spread (beta_w)
    causally using trailing signed-volume z-score magnitude |psi_{t-1}|."""
    trades_df = trades_base.with_columns(pl.Series("is_buyer_maker", ~taker_buy))

    tr_ts = trades_base["exchange_ts"].to_numpy()
    tr_qty = trades_base["qty"].to_numpy()
    svol = np.where(taker_buy, tr_qty, -tr_qty)
    cum_svol = np.concatenate(([0.0], np.cumsum(svol)))

    d_ts = depth_base["exchange_ts"].to_numpy()
    idx_hi = np.searchsorted(tr_ts, d_ts, side="left")  # strictly past trades (< d_ts)
    idx_lo = np.maximum(0, idx_hi - 50)
    win_svol = cum_svol[idx_hi] - cum_svol[idx_lo]
    scale = np.nanstd(win_svol) + 1e-12
    abs_psi = np.abs(np.tanh(win_svol / scale))

    depth_mult = np.exp(-beta_q * abs_psi)
    spr_add = 0.5 * tick * beta_w * abs_psi

    exprs = [
        (pl.col("bid_px_0") - pl.Series(spr_add)).alias("bid_px_0"),
        (pl.col("ask_px_0") + pl.Series(spr_add)).alias("ask_px_0"),
        *[(pl.col(f"bid_sz_{i}") * pl.Series(depth_mult)).alias(f"bid_sz_{i}") for i in range(N_LEVELS)],
        *[(pl.col(f"ask_sz_{i}") * pl.Series(depth_mult)).alias(f"ask_sz_{i}") for i in range(N_LEVELS)],
    ]
    return depth_base.with_columns(exprs), trades_df


def main() -> None:
    data = fetch_bybit_l2_slice("2026-11-15", max_updates=60_000)
    depth_base, trades_base, spot = data["depth"], data["trades"], data["spot"]
    spine = freeze_observed_spine(trades_base)
    n_tr = len(spine.exchange_ts)
    print(f"Genuine L2 base: {depth_base.height:,} L2 states | {n_tr:,} trades | buy_frac={spine.obs_buy_frac:.4f}")

    # 1. Realized Sign vs Signed-Volume Autocorrelation Diagnostics
    acf_rows = []
    obs_d = compute_autocorr_diagnostics(spine.obs_buy, spine.qty)
    acf_rows.append({"stream": "observed_bybit_raw", "target_rho": float("nan"), "latent_rho": float("nan"), **{k: round(v, 4) for k, v in obs_d.items()}})

    bp_s = generate_block_permuted_signs(spine.obs_buy, block_len=50, seed=42)
    bp_d = compute_autocorr_diagnostics(bp_s, spine.qty)
    acf_rows.append({"stream": "block_perm_null(50)", "target_rho": 0.0, "latent_rho": 0.0, **{k: round(v, 4) for k, v in bp_d.items()}})

    for rho_t in [0.0, 0.25, 0.50, 0.75]:
        s_ar, r_lat = generate_ar1_signs(n_tr, rho_t, spine.obs_buy_frac, seed=42)
        d_ar = compute_autocorr_diagnostics(s_ar, spine.qty)
        acf_rows.append({"stream": f"ar1_calibrated({rho_t:.2f})", "target_rho": rho_t, "latent_rho": round(r_lat, 4), **{k: round(v, 4) for k, v in d_ar.items()}})

    print("\n=== 1. REALIZED AUTOCORRELATION DIAGNOSTICS (SIGN vs SIGNED-VOLUME) ===")
    with pl.Config(tbl_cols=15, tbl_width_chars=170):
        print(pl.DataFrame(acf_rows))

    # 2. 12-Cell Factorial Grid across 6 paired trajectory seeds
    rhos = [0.0, 0.25, 0.50, 0.75]
    endo_levels = [("none", 0.0, 0.0), ("mod", 0.6, 1.5), ("high", 1.2, 3.0)]
    seeds = [101, 202, 303, 404, 505, 606]
    raw_runs = []

    base_bid0 = float(depth_base["bid_sz_0"].mean())
    base_spr0 = float((depth_base["ask_px_0"] - depth_base["bid_px_0"]).mean())

    for seed in seeds:
        for rho_t in rhos:
            signs, _ = generate_ar1_signs(n_tr, rho_t, spine.obs_buy_frac, seed=seed)
            for endo_lbl, bq, bw in endo_levels:
                d_sim, t_sim = apply_l2_endogenous_response(depth_base, trades_base, signs, bq, bw)
                feats = build_features(d_sim, spot)
                rel_depth = float(d_sim["bid_sz_0"].mean()) / base_bid0
                rel_spr = float((d_sim["ask_px_0"] - d_sim["bid_px_0"]).mean()) / base_spr0

                for sname in ("as_inventory", "as_toxicity"):
                    df_f, summ = run_simulation(
                        feats, d_sim, t_sim, STRATEGIES[sname], sname, "conservative",
                        SimConfig(bootstrap_blocks=50),
                    )
                    mo100 = float(summ.filter(pl.col("metric") == "mean_mo_100ms_per_fill")["value"][0]) if summ.height else 0.0
                    be_bps = float(summ.filter(pl.col("metric") == "breakeven_fee_bps")["value"][0]) if summ.height else 0.0
                    rms_inv = float(summ.filter(pl.col("metric") == "rms_inv")["value"][0]) if summ.height else 0.0
                    if df_f.height > 0:
                        sq = np.where(df_f["side"].to_numpy() == "buy", df_f["qty"].to_numpy(), -df_f["qty"].to_numpy())
                        frac_cap = float(np.mean(np.abs(np.cumsum(sq)) >= 1.85))
                    else:
                        frac_cap = 0.0

                    raw_runs.append({
                        "seed": seed, "rho": rho_t, "endo": endo_lbl, "strategy": sname,
                        "n_fills": df_f.height, "mo_100ms": mo100, "be_fee_bps": be_bps,
                        "rms_inv": rms_inv, "frac_cap": frac_cap,
                        "rel_depth": rel_depth, "rel_spr": rel_spr,
                    })

    runs_df = pl.DataFrame(raw_runs)
    cell_summary = (
        runs_df.group_by(["strategy", "rho", "endo"])
        .agg([
            pl.mean("n_fills").round(1).alias("fills"),
            pl.mean("mo_100ms").round(3).alias("mo_100ms"),
            pl.mean("be_fee_bps").round(3).alias("be_bps"),
            pl.mean("rms_inv").round(3).alias("rms_inv"),
            pl.mean("frac_cap").round(3).alias("frac_cap"),
            pl.mean("rel_depth").round(3).alias("rel_depth"),
            pl.mean("rel_spr").round(3).alias("rel_spr"),
        ])
        .sort(["strategy", "rho", "endo"])
    )
    print("\n=== 2. 12-CELL L2 FACTORIAL SUMMARY (PAIRED-SEED MEANS) ===")
    with pl.Config(tbl_rows=30, tbl_cols=12, tbl_width_chars=160):
        print(cell_summary)

    # 3. Difference-in-Differences Interaction Contrasts Delta_int(rho, beta)
    did_rows = []
    for sname in ("as_inventory", "as_toxicity"):
        sub = runs_df.filter(pl.col("strategy") == sname)
        for rho_t in [0.25, 0.50, 0.75]:
            for endo_lbl in ["mod", "high"]:
                y_rb = sub.filter((pl.col("rho") == rho_t) & (pl.col("endo") == endo_lbl)).sort("seed")
                y_r0 = sub.filter((pl.col("rho") == rho_t) & (pl.col("endo") == "none")).sort("seed")
                y_0b = sub.filter((pl.col("rho") == 0.0) & (pl.col("endo") == endo_lbl)).sort("seed")
                y_00 = sub.filter((pl.col("rho") == 0.0) & (pl.col("endo") == "none")).sort("seed")

                did_mo = y_rb["mo_100ms"].to_numpy() - y_r0["mo_100ms"].to_numpy() - y_0b["mo_100ms"].to_numpy() + y_00["mo_100ms"].to_numpy()
                did_be = y_rb["be_fee_bps"].to_numpy() - y_r0["be_fee_bps"].to_numpy() - y_0b["be_fee_bps"].to_numpy() + y_00["be_fee_bps"].to_numpy()
                did_inv = y_rb["rms_inv"].to_numpy() - y_r0["rms_inv"].to_numpy() - y_0b["rms_inv"].to_numpy() + y_00["rms_inv"].to_numpy()

                did_rows.append({
                    "strategy": sname, "rho": rho_t, "endo": endo_lbl,
                    "did_mo_100ms": round(float(np.mean(did_mo)), 3),
                    "did_mo_se": round(float(np.std(did_mo, ddof=1) / np.sqrt(len(did_mo))), 3),
                    "did_be_bps": round(float(np.mean(did_be)), 3),
                    "did_rms_inv": round(float(np.mean(did_inv)), 3),
                })

    print("\n=== 3. DIFFERENCE-IN-DIFFERENCES INTERACTION CONTRASTS Delta_int(rho, beta) ===")
    with pl.Config(tbl_rows=20, tbl_cols=10, tbl_width_chars=150):
        print(pl.DataFrame(did_rows))


if __name__ == "__main__":
    main()
