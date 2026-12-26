"""Continuous ranked probability score, the measure of the challenge. Lower is better, unit degC."""
import numpy as np
from scipy.stats import norm


def crps_ensemble(samples, y):
    """samples: (n, members), y: (n,). Same definition as scoringRules::crps_sample(method = "edf")."""
    x = np.sort(np.asarray(samples, dtype=float), axis=1)
    m = x.shape[1]
    rank = 2 * np.arange(1, m + 1) - m - 1
    return np.abs(x - np.asarray(y)[:, None]).mean(1) - (x * rank).sum(1) / m ** 2


def crps_normal(mu, sigma, y):
    """Closed form, same as scoringRules::crps_norm."""
    z = (y - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
