"""Error process and scores."""
import numpy as np
import pytest
from scipy.stats import norm

from neonwater import errors
from neonwater.scores import crps_ensemble, crps_normal


def test_without_observations_the_error_has_full_size():
    m, p = errors.filter_state(np.full(50, np.nan), 0.4)
    assert np.allclose(m, 0)
    assert p.sum() == pytest.approx(1.0)
    x = errors.sample(m, p, 0.4, 35, 20000, np.random.default_rng(0))
    assert np.allclose(x.std(1), 1.0, atol=0.03)
    assert np.allclose(x.mean(1), 0.0, atol=1e-9)      # mirrored paths


def test_after_an_observation_the_error_is_known_and_is_forgotten_slowly():
    m, p = errors.filter_state(np.full(80, 1.5), 0.4)
    assert m.sum() == pytest.approx(1.5, abs=0.02)
    x = errors.sample(m, p, 0.4, 400, 4000, np.random.default_rng(0))
    assert x[0].mean() > x[20].mean() > x[399].mean()
    assert abs(x[399].mean()) < 0.05
    assert x[0].std() < x[5].std() < x[399].std()


def test_a_gap_in_the_observations_widens_the_uncertainty():
    z = np.full(60, 0.5)
    fresh = errors.filter_state(z, 0.5)[1].sum()
    z[-20:] = np.nan
    assert errors.filter_state(z, 0.5)[1].sum() > 5 * fresh


def test_share_of_the_fast_error_is_recovered():
    rng, n = np.random.default_rng(2), 6000
    x = np.zeros((2, n))
    for i, (tau, var) in enumerate(((errors.TAU_FAST, 0.7), (errors.TAU_SLOW, 0.3))):
        phi = np.exp(-1 / tau)
        for k in range(1, n):
            x[i, k] = phi * x[i, k - 1] + np.sqrt(var * (1 - phi ** 2)) * rng.standard_normal()
    assert errors.share_fast(x.sum(0)) == pytest.approx(0.7, abs=0.12)


def test_seasonal_size():
    day = np.tile(np.arange(1.0, 366.0), 6)
    r = np.where((day > 150) & (day < 240), 2.0, 0.5) * np.random.default_rng(3).standard_normal(len(day))
    size = errors.seasonal_size(r, day)
    assert size[6] == pytest.approx(2.0, abs=0.35)     # July
    assert size[0] == pytest.approx(0.5, abs=0.2)      # January
    assert errors.size_on(size, np.array([15.75]))[0] == pytest.approx(size[0])
    assert errors.size_on(size, np.array([1.0, 366.0])).min() > 0.3


def test_crps_of_a_large_normal_sample_equals_the_closed_form():
    q = norm.ppf((np.arange(4000) + 0.5) / 4000)
    for mu, sigma, y in ((10.0, 1.0, 10.3), (5.0, 2.0, 9.0)):
        assert crps_ensemble((mu + sigma * q)[None], [y])[0] == pytest.approx(crps_normal(mu, sigma, y), rel=2e-3)


def test_crps_by_hand():
    # members 1 and 3, observation 2: mean distance 1, half mean difference of all pairs 0.5
    assert crps_ensemble([[1.0, 3.0]], [2.0])[0] == pytest.approx(0.5)
