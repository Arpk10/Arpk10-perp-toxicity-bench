"""Passive-quoting simulator: two fill models x three quoting strategies.

Design notes
------------
* Event-driven outer loop over depth events (one iteration per quote update).
* Strictly causal queue-depletion approximation: checks displayed depth at the
  time the quote was posted (i - 1), enforces max_inventory per individual fill,
  and supports explicit quote wire-latency delay (quote_latency_ns).
* Markouts and bootstrap CIs are computed vectorised afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import polars as pl

MARKOUT_HORIZONS_NS: dict[str, int] = {
    "mo_100ms": 100_000_000,
    "mo_500ms": 500_000_000,
    "mo_2s": 2_000_000_000,
    "mo_10s": 10_000_000_000,
}

FillModelName = Literal["optimistic", "conservative"]
StrategyName = Literal["symmetric", "as_inventory", "as_toxicity"]


@dataclass(frozen=True)
class StrategyState:
    mid: float
    sigma: float          # rvol estimate (per event)
    q: float              # inventory, + long
    t: float              # session fraction elapsed [0,1]
    ofi_z: float          # causal OFI z-score
    ps_div: float         # perp-spot micro-price divergence


class Strategy(Protocol):
    def quotes(self, s: StrategyState) -> tuple[float, float]: ...


@dataclass(frozen=True)
class Symmetric:
    """(1) Symmetric quoting: mid +/- half_spread."""
    half_spread: float = 0.6

    def quotes(self, s: StrategyState) -> tuple[float, float]:
        return s.mid - self.half_spread, s.mid + self.half_spread


@dataclass(frozen=True)
class AvellanedaStoikov:
    """(2)/(3) Avellaneda-Stoikov quoting."""
    gamma: float = 0.1
    base_spread: float = 1.2
    max_skew: float = 5.0
    toxicity_on: bool = False
    toxicity_widen: float = 2.0
    toxicity_tilt: float = 2.0

    def quotes(self, s: StrategyState) -> tuple[float, float]:
        t_rem = max(1e-6, 1.0 - s.t)
        r = s.mid - np.clip(s.q * self.gamma * s.sigma ** 2 * t_rem,
                            -self.max_skew, self.max_skew)
        w = self.base_spread * max(0.5, s.sigma * 100.0)
        if self.toxicity_on:
            sig = 0.5 * (np.tanh(s.ofi_z) + np.tanh(s.ps_div))
            r -= self.toxicity_tilt * sig
            w += self.toxicity_widen * abs(sig)
        return r - w / 2.0, r + w / 2.0


STRATEGIES: dict[StrategyName, Strategy] = {
    "symmetric": Symmetric(),
    "as_inventory": AvellanedaStoikov(toxicity_on=False),
    "as_toxicity": AvellanedaStoikov(toxicity_on=True),
}


@dataclass(frozen=True)
class SimConfig:
    maker_fee_bps: float = 0.2 / 100          # 2 bps default stress test
    max_inventory: float = 2.0
    quote_latency_ns: int = 0                 # wire delay before posted quote reaches matching engine
    bootstrap_blocks: int = 200
    block_len: int = 250
    seed: int = 42
    max_fills_per_event: int = 100_000


@dataclass
class FillEvent:
    ts: int
    side: Literal["buy", "sell"]
    price: float
    qty: float


def run_simulation(features: pl.DataFrame, depth: pl.DataFrame, trades: pl.DataFrame,
                   strategy: Strategy, strategy_name: StrategyName,
                   fill_model: FillModelName, cfg: SimConfig = SimConfig()
                   ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (per-fill frame with markouts, summary frame with bootstrap CIs)."""
    ts = features["exchange_ts"].to_numpy()
    mid = features["mid"].to_numpy()
    sig = np.abs(np.nan_to_num(features["rvol"].to_numpy(), nan=0.0))
    ofi = np.nan_to_num(features["ofi_10"].to_numpy(), nan=0.0)
    psd = np.nan_to_num(features["ps_div"].to_numpy(), nan=0.0)
    n = len(ts)

    tts = trades["exchange_ts"].to_numpy()
    tpx = trades["price"].to_numpy()
    tqty = trades["qty"].to_numpy()
    t_bm = trades["is_buyer_maker"].to_numpy()     # True => taker SELL
    tr_ptr = 0

    bid_sz0 = depth["bid_sz_0"].to_numpy()
    ask_sz0 = depth["ask_sz_0"].to_numpy()

    fills: list[FillEvent] = []
    q = 0.0
    # Active quote on the matching engine and pending quote in flight
    active_qb = active_qa = mid[0]
    active_bsz = bid_sz0[0]
    active_asz = ask_sz0[0]
    pending_ts = ts[0]
    pending_qb = pending_qa = mid[0]
    pending_bsz = bid_sz0[0]
    pending_asz = ask_sz0[0]

    for i in range(n):
        hi = ts[i]
        # Activate pending quote if it reached the matching engine before hi
        if pending_ts <= hi:
            active_qb, active_qa = pending_qb, pending_qa
            active_bsz, active_asz = pending_bsz, pending_asz

        end = np.searchsorted(tts, hi, side="right")
        if end > tr_ptr:
            px = tpx[tr_ptr:end]
            qty = tqty[tr_ptr:end]
            bm = t_bm[tr_ptr:end]
            tseg = tts[tr_ptr:end]

            # If pending quote arrives mid-interval, split or use active quote prior to arrival
            eligible = tseg >= pending_ts if cfg.quote_latency_ns > 0 else np.ones(len(tseg), dtype=bool)
            qb_eff = np.where(eligible, pending_qb, active_qb)
            qa_eff = np.where(eligible, pending_qa, active_qa)
            bsz_eff = np.where(eligible, pending_bsz, active_bsz)
            asz_eff = np.where(eligible, pending_asz, active_asz)

            if fill_model == "optimistic":
                m_bid = (~bm) & (px <= qb_eff)
                m_ask = bm & (px >= qa_eff)
            else:
                # Depth-depletion approximation: cumulative taker flow since quote arrival
                # must exceed displayed top-of-book size at quote arrival.
                cs_b = np.cumsum(np.where(~bm, qty, 0.0))
                cs_a = np.cumsum(np.where(bm, qty, 0.0))
                m_bid = (~bm) & (px <= qb_eff) & (cs_b > bsz_eff)
                m_ask = bm & (px >= qa_eff) & (cs_a > asz_eff)

            cand = np.flatnonzero(m_bid | m_ask)
            for k in cand:
                g_idx = tr_ptr + int(k)
                f_qty = float(tqty[g_idx])
                if m_bid[k]:
                    if q + f_qty <= cfg.max_inventory + 1e-12:
                        fills.append(FillEvent(int(tts[g_idx]), "buy", float(tpx[g_idx]), f_qty))
                        q += f_qty
                else:
                    if q - f_qty >= -cfg.max_inventory - 1e-12:
                        fills.append(FillEvent(int(tts[g_idx]), "sell", float(tpx[g_idx]), f_qty))
                        q -= f_qty
            tr_ptr = end

        # Advance active state with any newly arrived quote before computing next quote
        if pending_ts <= hi:
            active_qb, active_qa = pending_qb, pending_qa
            active_bsz, active_asz = pending_bsz, pending_asz

        st = StrategyState(mid=mid[i], sigma=max(sig[i], 1e-8), q=q,
                           t=i / max(n - 1, 1), ofi_z=ofi[i], ps_div=psd[i])
        pending_qb, pending_qa = strategy.quotes(st)
        pending_bsz, pending_asz = float(bid_sz0[i]), float(ask_sz0[i])
        pending_ts = int(hi) + int(cfg.quote_latency_ns)

    empty_schema = {"ts": pl.Int64, "side": pl.Utf8, "price": pl.Float64, "qty": pl.Float64,
                    **{k: pl.Float64 for k in MARKOUT_HORIZONS_NS},
                    "gross_pnl_100ms": pl.Float64, "fee": pl.Float64,
                    "markout_pnl_100ms_net": pl.Float64,
                    "strategy": pl.Utf8, "fill_model": pl.Utf8}
    if not fills:
        return pl.DataFrame(schema=empty_schema), pl.DataFrame()

    fts = np.array([f.ts for f in fills], dtype=np.int64)
    fpx = np.array([f.price for f in fills])
    fqty = np.array([f.qty for f in fills])
    sgn = np.array([1.0 if f.side == "buy" else -1.0 for f in fills])
    mo_cols: dict[str, np.ndarray] = {}
    for name, h in MARKOUT_HORIZONS_NS.items():
        idx = np.clip(np.searchsorted(ts, fts + h, side="left"), 0, n - 1)
        mo_cols[name] = (mid[idx] - fpx) * sgn

    gross_100 = mo_cols["mo_100ms"] * fqty
    fee = fqty * fpx * cfg.maker_fee_bps
    pnl_net = gross_100 - fee

    df = pl.DataFrame({
        "ts": fts,
        "side": pl.Series([f.side for f in fills]),
        "price": fpx, "qty": fqty,
        **mo_cols,
        "gross_pnl_100ms": gross_100,
        "fee": fee,
        "markout_pnl_100ms_net": pnl_net,
        "strategy": pl.Series([strategy_name] * len(fills)),
        "fill_model": pl.Series([fill_model] * len(fills)),
    })

    rows = []
    for name in MARKOUT_HORIZONS_NS:
        x = mo_cols[name]
        lo, hi = _block_bootstrap_ci(x, cfg.block_len, cfg.bootstrap_blocks, cfg.seed)
        rows.append({"strategy": strategy_name, "fill_model": fill_model,
                     "metric": f"mean_{name}_per_fill", "value": float(np.nanmean(x)),
                     "ci_lo": lo, "ci_hi": hi, "n_fills": len(x)})

    lo_g, hi_g = _block_bootstrap_ci(gross_100, cfg.block_len, cfg.bootstrap_blocks, cfg.seed + 2)
    rows.append({"strategy": strategy_name, "fill_model": fill_model,
                 "metric": "total_gross_pnl_100ms", "value": float(np.nansum(gross_100)),
                 "ci_lo": lo_g * len(gross_100), "ci_hi": hi_g * len(gross_100), "n_fills": len(gross_100)})

    lo, hi = _block_bootstrap_ci(pnl_net, cfg.block_len, cfg.bootstrap_blocks, cfg.seed + 1)
    rows.append({"strategy": strategy_name, "fill_model": fill_model,
                 "metric": "total_net_pnl_100ms", "value": float(np.nansum(pnl_net)),
                 "ci_lo": lo * len(pnl_net), "ci_hi": hi * len(pnl_net), "n_fills": len(pnl_net)})

    signed_qty = np.where(df["side"].to_numpy() == "buy", fqty, -fqty)
    inv_arr = np.cumsum(signed_qty)
    max_inv = float(np.nanmax(np.abs(inv_arr)))
    rms_inv = float(np.sqrt(np.nanmean(inv_arr ** 2)))
    valid_pnl = pnl_net[~np.isnan(pnl_net)]
    pnl_sharpe = float(np.mean(valid_pnl) / np.std(valid_pnl) * np.sqrt(len(valid_pnl))) if len(valid_pnl) > 1 and np.std(valid_pnl) > 0 else 0.0

    valid_m = ~np.isnan(gross_100)
    notional = float(np.sum(fpx[valid_m] * fqty[valid_m]))
    gross_edge = float(np.sum(gross_100[valid_m]))
    be_bps = (gross_edge / notional * 1e4) if notional > 0 else 0.0

    for m_name, m_val in [("max_abs_inv", max_inv), ("rms_inv", rms_inv), ("pnl_sharpe", pnl_sharpe), ("breakeven_fee_bps", be_bps)]:
        rows.append({"strategy": strategy_name, "fill_model": fill_model,
                     "metric": m_name, "value": m_val,
                     "ci_lo": m_val, "ci_hi": m_val, "n_fills": len(pnl_net)})
    return df, pl.DataFrame(rows)


def _block_bootstrap_ci(x: np.ndarray, block_len: int, n_boot: int,
                        seed: int) -> tuple[float, float]:
    """Moving-block bootstrap percentile CI of the mean."""
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    n = len(x)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return float(x[0]), float(x[0])
    if n < block_len * 2:
        idx = rng.integers(0, n, size=(n_boot, n))
        means = x[idx].mean(axis=1)
        return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    n_blocks = n // block_len
    starts_all = np.arange(0, n - block_len)
    means = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.choice(starts_all, size=n_blocks, replace=True)
        means[b] = np.concatenate([x[s: s + block_len] for s in starts]).mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
