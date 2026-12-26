"""Physics: limits and conservation that must hold whatever the constants are."""
import numpy as np
import pytest

from neonwater import fit
from neonwater.model import EPS, SIGMA, bowen, e_sat, equilibrium, simulate

DAYS = np.arange(1.0, 366.0)


def weather(n=365, ta=15.0, rh=0.7, sw=180.0, lw=330.0, u=2.0):
    return np.array([np.full(n, x) for x in (ta, rh * e_sat(ta), sw, lw, u)])


def theta(depth=2.0, sky=0.8, wind=1.0, offset=0.0, source=1e-6, mean=10.0):
    return np.array([np.log(depth), sky, np.log(wind), offset, np.log(source), mean, 0, 0, 0, 0])


def test_net_heat_flux_is_zero_at_the_equilibrium_temperature():
    ta, ea, sw, lw, u = w = weather(3)
    g = bowen(300.0)
    te, k = equilibrium(w, 0.8, 1.0, 0.0, g)
    f = 4.4 + 1.82 * u
    flux = (0.8 * 0.94 * sw + EPS * (0.8 * lw + 0.2 * SIGMA * (ta + 273.15) ** 4) - EPS * SIGMA * (te + 273.15) ** 4
            - f * (e_sat(te) - ea + g * (te - ta)))
    assert np.abs(flux).max() < 1e-3
    assert (k > 5).all() and (k < 100).all()          # textbook range of the exchange coefficient, W/m2/K


def test_steady_weather_ends_at_equilibrium_from_both_sides():
    w, g = weather(), bowen(0.0)
    te, _ = equilibrium(w, 0.8, 1.0, 0.0, g)
    for start in (2.0, 35.0):
        _, end = simulate(theta(), w, DAYS, g, start=start)
        assert end[-1] == pytest.approx(te[-1], abs=0.01)


def test_time_constant_is_heat_capacity_over_exchange_coefficient():
    w, g = weather(), bowen(0.0)
    te, k = equilibrium(w, 0.8, 1.0, 0.0, g)
    _, end = simulate(theta(depth=3.0), w, DAYS, g, start=te[0] + 5.0)
    tau = 1000 * 4186 * 3.0 / k[0] / 86400
    assert end[9] - te[0] == pytest.approx(5.0 * np.exp(-10 / tau), rel=0.01)


def test_strong_source_fixes_the_temperature_and_water_does_not_freeze():
    _, end = simulate(theta(source=1e5, mean=12.0), weather(), DAYS, bowen(0.0), start=25.0)
    assert end[-1] == pytest.approx(12.0, abs=0.05)
    mean, _ = simulate(theta(), weather(ta=-30.0, sw=10.0, lw=150.0), DAYS, bowen(0.0), start=1.0)
    assert mean.min() >= 0.0


def test_members_are_calculated_independently():
    a, b, g = weather(ta=10.0), weather(ta=20.0), bowen(0.0)
    both, _ = simulate(theta(), np.stack([a, b], axis=2), DAYS[:, None], g, start=np.array([10.0, 10.0]))
    one, _ = simulate(theta(), b, DAYS, g, start=10.0)
    assert np.allclose(both[:, 1], one)


def test_fit_finds_the_constants_of_an_artificial_stream():
    rng = np.random.default_rng(1)
    n = 1200
    day = np.arange(n) % 365 + 1.0
    season = -np.cos(2 * np.pi * (day - 20) / 365)
    ta = 10 + 10 * season + 4 * np.convolve(rng.standard_normal(n + 4), np.ones(5) / 5, "valid") * 2
    w = np.array([ta, 0.7 * e_sat(ta), 170 + 100 * season, 300 + 50 * season, np.full(n, 2.0)])
    g, true = bowen(500.0), theta(depth=0.8, sky=0.6, wind=0.7, source=15.0, mean=11.0)
    y = simulate(true, w, day, g)[0] + 0.3 * rng.standard_normal(n)
    y[rng.random(n) < 0.3] = np.nan
    found = fit.fit(y, w, day, g, fit.prior("Wadeable Stream", ta.mean()))
    new = weather(120, ta=25.0)                        # weather that was not in the fit
    error = simulate(found, new, DAYS[:120], g)[0] - simulate(true, new, DAYS[:120], g)[0]
    assert np.abs(error[60:]).max() < 1.0
