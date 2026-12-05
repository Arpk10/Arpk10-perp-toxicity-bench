import numpy as np



def test_bivariate_hawkes_stability_and_clustering():
    import pytest
    from src.persistence_exp import BivariateHawkesConfig, check_hawkes_stability, generate_bivariate_hawkes_stream

    # Unstable spectral radius must raise ValueError
    with pytest.raises(ValueError):
        check_hawkes_stability(BivariateHawkesConfig(mean_rate_hz=100.0, branching_self=0.70, branching_cross=0.35))

    # Stable self-exciting process produces over-dispersed arrivals (CV > 1) and positive sign ACF
    cfg = BivariateHawkesConfig(mean_rate_hz=120.0, p_buy=0.52, branching_self=0.55, branching_cross=0.10, beta_hz=25.0)
    spine, diag = generate_bivariate_hawkes_stream(40_000, 1_700_000_000_000_000_000, np.array([0.05, 0.10, 0.25]), cfg, seed=99)
    assert len(spine.exchange_ts) == 40_000
    assert np.all(np.diff(spine.exchange_ts) >= 0)
    assert diag["interarrival_cv"] > 1.15
    assert diag["interarrival_acf1"] > 0.05
    assert diag["sign_acf_1"] > 0.08
    assert abs(diag["buy_frac"] - 0.52) < 0.03
