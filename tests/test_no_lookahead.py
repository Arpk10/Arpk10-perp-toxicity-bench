"""No-lookahead-bias test suite + positive controls."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from src.ingest import SynthConfig, generate_synthetic
from src.features import build_features, build_features_full_sample_norm, FEATURE_NAMES
from src.simulator import STRATEGIES, run_simulation, SimConfig
from src import provenance_audit as pa


@pytest.fixture(scope="module")
def synth():
    return generate_synthetic(SynthConfig(n_events=8_000, seed=11))


@pytest.fixture(scope="module")
def t0(synth):
    ts = synth["depth"]["exchange_ts"].to_numpy()
    return int(ts[len(ts) // 2])


def test_features_causal(synth, t0):
    r = pa.check_feature_invariance(synth["depth"], synth["spot"], t0)
    assert r.passed, r.detail


def test_quotes_causal(synth, t0):
    feats = build_features(synth["depth"], synth["spot"])
    r = pa.check_quote_invariance(feats, t0)
    assert r.passed, r.detail


def test_decisions_causal(synth, t0):
    feats = build_features(synth["depth"], synth["spot"])
    r = pa.check_decision_invariance(feats, synth["depth"], synth["trades"], t0)
    assert r.passed, r.detail


def test_positive_control_full_sample_norm_leaks(synth, t0):
    good = build_features(synth["depth"], synth["spot"])
    bad = build_features_full_sample_norm(synth["depth"], synth["spot"])
    fa = good.filter(pl.col("exchange_ts") <= t0).sort("exchange_ts")
    fb = bad.filter(pl.col("exchange_ts") <= t0).sort("exchange_ts")
    assert not np.array_equal(fa["ofi_1"].to_numpy(), fb["ofi_1"].to_numpy())


def test_positive_control_unlagged_spot_inflates_pnl(synth, t0):
    r = pa.positive_control_unlagged_spot(synth["depth"], synth["spot"], synth["trades"], t0)
    assert r.passed, r.detail


def test_e2e_all_strategies_fill_models(synth):
    feats = build_features(synth["depth"], synth["spot"])
    for sname, strat in STRATEGIES.items():
        for fmodel in ("optimistic", "conservative"):
            df, summ = run_simulation(feats, synth["depth"], synth["trades"],
                                      strat, sname, fmodel, SimConfig(bootstrap_blocks=50))
            assert "mo_100ms" in df.columns and "mo_10s" in df.columns
            if summ.height:
                row = summ.filter(pl.col("metric") == "total_net_pnl_100ms")
                assert row.height == 1
                assert row["ci_lo"][0] <= row["ci_hi"][0]


def test_trailing_window_not_centered():
    # direct unit check: trailing_sum uses only past
    from src.features import trailing_sum
    x = np.arange(10, dtype=float)
    out = trailing_sum(x, 3)
    assert out[4] == x[2] + x[3] + x[4]
    assert out[0] == x[0]
    # perturb the future
    x2 = x.copy(); x2[7:] = 999
    assert np.array_equal(out[:7], trailing_sum(x2, 3)[:7])
