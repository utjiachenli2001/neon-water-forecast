"""Fitted error process: what the heat balance does not explain.

    observed - model = s(day of year) * (fast + slow)

fast and slow are two independent first-order (Ornstein-Uhlenbeck) processes
with the time constants TAU_FAST and TAU_SLOW and the variances c and 1 - c.
Per site the seasonal size s and the share c are fitted. A Kalman filter gives
both errors at the last observation; from there they decay towards zero and
their uncertainty grows to its full size.
"""
import numpy as np

TAU_FAST = 3.0      # days
TAU_SLOW = 120.0    # days
BANDWIDTH = 20.0    # days, smoothing of the seasonal size
PRIOR_DAYS = 30.0   # weight of the all-year size in the seasonal size
MIN_SIZE = 0.1      # K
MAX_LAG = 60        # days, used for the share c
INFLATION = 1.2     # errors on new days are larger than on the days of the fit
MID_MONTH = 15.75 + 30.5 * np.arange(12)     # day of year


def seasonal_size(residual, day_of_year):
    """Smooth root mean square of the residual at the middle of the twelve months."""
    ok = np.isfinite(residual)
    r2, d = residual[ok] ** 2, day_of_year[ok]
    r2 = np.minimum(r2, np.quantile(r2, 0.995))        # single sensor faults must not dominate
    gap = np.abs(MID_MONTH[:, None] - d[None])
    gap = np.minimum(gap, 366 - gap)
    k = np.exp(-0.5 * (gap / BANDWIDTH) ** 2)
    return np.maximum(np.sqrt((k @ r2 + PRIOR_DAYS * r2.mean()) / (k.sum(1) + PRIOR_DAYS)), MIN_SIZE)


def size_on(size, day_of_year):
    """Size of the error on given days, linear between the middles of the months."""
    x = np.concatenate([[MID_MONTH[-1] - 366], MID_MONTH, [MID_MONTH[0] + 366]])
    return np.interp(day_of_year, x, np.concatenate([[size[-1]], size, [size[0]]]))


def share_fast(z, common=0.5, weight=1.0):
    """Least-squares share c of the fast error from the autocorrelation of the scaled residual."""
    v = np.nanmean(z ** 2)
    a = b = 0.0
    for lag in range(1, MAX_LAG + 1):
        x = z[lag:] * z[:-lag]
        n = np.isfinite(x).sum()
        if n < 30:
            continue
        fast, slow = np.exp(-lag / TAU_FAST), np.exp(-lag / TAU_SLOW)
        a += (fast - slow) * (np.nanmean(x) / v - slow)
        b += (fast - slow) ** 2
    return float(np.clip((a + weight * common) / (b + weight), 0.05, 0.95))


def filter_state(z, c):
    """Kalman filter through the scaled residuals z (NaN = no observation), oldest first.

    Returns mean (2,) and covariance (2, 2) of (fast, slow) on the last day of z."""
    phi = np.exp(-1 / np.array([TAU_FAST, TAU_SLOW]))
    full = np.array([c, 1 - c])
    m, p = np.zeros(2), np.diag(full)
    for i, y in enumerate(z):
        if i:
            m = phi * m
            p = p * np.outer(phi, phi) + np.diag(full * (1 - phi ** 2))
        if np.isfinite(y):
            gain = p.sum(1) / (p.sum() + 1e-3)
            m = m + gain * (np.clip(y, -4, 4) - m.sum())
            p = p - np.outer(gain, p.sum(0))
    return m, p


def sample(m, p, c, days, draws, rng):
    """Random paths of fast + slow for the `days` days after the last day of z.

    draws must be even: every path is accompanied by its mirror image around the mean path.
    Returns (days, draws)."""
    half = draws // 2
    phi = np.exp(-1 / np.array([TAU_FAST, TAU_SLOW]))[:, None]
    noise = np.sqrt(np.array([c, 1 - c])[:, None] * (1 - phi ** 2))
    x = np.linalg.cholesky(p + 1e-9 * np.eye(2)) @ rng.standard_normal((2, half))
    mean, out = m[:, None], np.empty((days, 2 * half))
    for n in range(days):
        x = phi * x + noise * rng.standard_normal((2, half))
        mean = phi * mean
        out[n] = np.concatenate([(mean + x).sum(0), (mean - x).sum(0)])
    return out
