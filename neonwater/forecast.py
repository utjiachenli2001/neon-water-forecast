"""One forecast: 35 daily means of water temperature per site as an ensemble.

    member path = heat balance driven by one GEFS member + one path of the error process

Reference day D is horizon 0. The newest weather forecast on day D started on
D-1, so the past weather is used up to D-2.
"""
import zlib

import numpy as np
import pandas as pd

from . import errors
from .data import as_array
from .model import WEATHER, bowen, simulate

HORIZON = 35
MEMBERS = 31       # weather members of GEFS
DRAWS = 8          # error paths per weather member; 31 * 8 = 248 ensemble members
WINDOW = 200       # days of past weather before the reference day
MIN_PAST = 45      # days needed to forget the unknown start temperature
MAX_AGE = 5        # days, oldest weather forecast that is still used


def day_of_year(days):
    return pd.DatetimeIndex(days).day_of_year.to_numpy(dtype=float)


def rng_for(reference, site):
    """Same day and site give the same random numbers, so a repeated run gives the same file."""
    return np.random.default_rng([int(f"{reference:%Y%m%d}"), zlib.crc32(site.encode())])


def heat_balance(constants, elevation, reference, past, weather, observed, rng):
    """(35, MEMBERS * DRAWS) samples for the days D+1 ... D+35.

    constants: dict with theta (10,), size (12 monthly values) and share
    past:      daily past weather, index = day, up to the day before the forecast starts
    weather:   forecast indexed by (member, day)
    observed:  Series of daily water temperature, may be empty or end long ago
    """
    gamma = bowen(elevation)
    first = weather.index.get_level_values("day").min()
    days = pd.date_range(max(past.index.min(), reference - pd.Timedelta(days=WINDOW)), first - pd.Timedelta(days=1))
    past = past.reindex(days).interpolate(limit=10, limit_direction="both")
    if len(days) < MIN_PAST or past.isna().any().any():
        raise ValueError("past weather is too short or has a long hole")

    doy = day_of_year(days)
    mean, end = simulate(constants["theta"], as_array(past), doy, gamma)
    z = (observed.reindex(days).to_numpy(dtype=float) - mean) / errors.size_on(constants["size"], doy)
    m, p = errors.filter_state(z, constants["share"])

    target = pd.date_range(first, reference + pd.Timedelta(days=HORIZON))
    cube = weather[list(WEATHER)].unstack("member")                    # (day, quantity x member)
    beyond = max((target[-1] - cube.index.max()).days, 1)
    cube = cube.reindex(target).ffill(limit=beyond)                    # last forecast day is held to the end
    members = cube.columns.get_level_values(1).unique()
    wx = np.stack([cube[q][members].to_numpy(dtype=float) for q in WEATHER])
    complete = np.flatnonzero(np.isfinite(wx).all(axis=(0, 1)))
    if len(complete) < 10:
        raise ValueError("fewer than ten complete weather members")
    wx = wx[:, :, np.resize(complete, MEMBERS)]                        # a missing member is replaced by another one
    doy = day_of_year(target)
    water, _ = simulate(constants["theta"], wx, doy[:, None], gamma, start=np.full(MEMBERS, end[-1]))

    water = np.tile(water, DRAWS)                                      # an error path and its mirror share a member
    error = errors.sample(m, p, constants["share"], len(target), MEMBERS * DRAWS, rng)
    out = np.maximum(water + errors.size_on(constants["size"], doy)[:, None] * error, 0.0)
    return out[-HORIZON:]


def climatology(reference, observed, rng, members=MEMBERS * DRAWS):
    """Fallback: mean and spread of all past observations around the same day of the year.

    A season without observations (ice) is bridged linearly from its last to its first observed days."""
    y = observed.dropna()
    y = y[y.index <= reference]
    if len(y) < 30:
        raise ValueError("fewer than 30 observations")
    value, year = y.to_numpy(), np.arange(1.0, 367.0)
    gap = np.abs(year[:, None] - day_of_year(y.index)[None])
    k = np.exp(-0.5 * (np.minimum(gap, 366 - gap) / 10.0) ** 2)
    seen = k.sum(1) > 5                                                # about five observations near this day of the year
    if not seen.any():
        raise ValueError("observations too scattered for a climatology")
    k = k[seen] / k[seen].sum(1, keepdims=True)
    mean = k @ value
    sd = np.sqrt(np.maximum(k @ value ** 2 - mean ** 2, 0.25))
    target = day_of_year(pd.date_range(reference + pd.Timedelta(days=1), periods=HORIZON))
    mean, sd = (np.interp(target, year[seen], q, period=366)[:, None] for q in (mean, sd))
    half = rng.standard_normal((1, members // 2))                      # one anomaly for the whole period
    return np.maximum(mean + sd * np.concatenate([half, -half], axis=1), 0.0)
