"""Regularised fit of the ten constants of one site.

The model runs freely through all past weather, without looking at the
observations, and the constants minimise

    sum over days of weight * rho((observed - model) / S0) + sum(((theta - prior) / width)^2)

rho is the soft-L1 loss. Daily errors are strongly correlated, therefore the
weight is 1 / CORRELATION, the share of one day in an independent value. It
halves every HALF_LIFE years because stream beds and sensors change.
"""
import numpy as np
from scipy.optimize import least_squares

from .model import simulate

S0 = 1.0            # K, scale of a normal error
CORRELATION = 5.0   # days
SPIN_UP = 60        # days at the start that are simulated but not compared
HALF_LIFE = 4.0     # years, older observations count less

#         ln_h          v     ln_w          da    ln_kg          g0   gc1    gs1    gc2    gs2
WIDTH = np.array([0.6, 0.20, 0.5, 2.0, 1.2, 3.0, 4.0, 4.0, 2.0, 2.0])
LOWER = np.array([np.log(0.03), 0.05, np.log(0.05), -8.0, np.log(0.05), -5.0, -20.0, -20.0, -10.0, -10.0])
UPPER = np.array([np.log(40.0), 1.00, np.log(3.0), 8.0, np.log(400.0), 35.0, 20.0, 20.0, 10.0, 10.0])


def prior(kind, mean_air, lake_depth=None):
    """Values expected before any water temperature is seen."""
    if kind == "Lake":
        h, v, w, kg = (lake_depth if lake_depth and lake_depth > 0 else 3.0), 0.90, 1.0, 1.0
    elif kind == "Non-wadeable River":
        h, v, w, kg = 3.0, 0.90, 1.0, 3.0
    else:                               # wadeable stream
        h, v, w, kg = 0.4, 0.50, 0.6, 20.0
    return np.array([np.log(h), v, np.log(w), 0.0, np.log(kg), np.clip(mean_air, 0.0, 30.0), 0.0, 0.0, 0.0, 0.0])


def fit(observed, weather, day_of_year, gamma, prior_mean, half_life=HALF_LIFE):
    """observed: (days,) with NaN for missing values; weather: (5, days). Returns the ten constants."""
    use = np.isfinite(observed)
    use[:SPIN_UP] = False
    wx = weather[:, :, None]
    doy = day_of_year[:, None]
    y = observed[use]
    age = (np.flatnonzero(use)[-1] - np.flatnonzero(use)) / 365.25
    weight = np.sqrt(0.5 ** (age / half_life) / CORRELATION)[:, None]

    def residuals(z):
        """z: scaled constants, one column per variant."""
        theta = (prior_mean[:, None] + WIDTH[:, None] * z)[:, None, :]
        mean, _ = simulate(theta, wx, doy, gamma)
        r = (mean[use] - y[:, None]) / S0
        r = np.sign(r) * np.sqrt(2 * (np.sqrt(1 + r ** 2) - 1))       # soft-L1
        return np.vstack([r * weight, z])

    def fun(z):
        return residuals(z[:, None])[:, 0]

    def jac(z):
        step = 1e-4
        variants = np.column_stack([z] + [z + step * np.eye(len(z))[i] for i in range(len(z))])
        r = residuals(variants)
        return (r[:, 1:] - r[:, :1]) / step

    lo, hi = (LOWER - prior_mean) / WIDTH, (UPPER - prior_mean) / WIDTH
    z0 = np.clip(np.zeros(len(WIDTH)), lo + 1e-3, hi - 1e-3)
    s = least_squares(fun, z0, jac=jac, bounds=(lo, hi), method="trf", max_nfev=60, ftol=1e-6, xtol=1e-6)
    return prior_mean + WIDTH * s.x
