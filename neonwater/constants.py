"""The constants of all sites: fitting, writing and reading data/site_constants.csv."""
import numpy as np
import pandas as pd

from . import errors, fit
from .data import as_array
from .forecast import day_of_year
from .model import bowen, simulate

MIN_OBSERVATIONS = 150      # with fewer daily values a site gets the simple fallback
PHYSICAL = ["depth_m", "sky_view", "wind_factor", "air_offset_K", "source_exchange_W_m2_K",
            "source_mean_C", "source_cos1_K", "source_sin1_K", "source_cos2_K", "source_sin2_K"]
SIZE = [f"error_size_{m:02d}_K" for m in range(1, 13)]
LOGARITHMIC = [0, 2, 4]     # depth, wind factor and source exchange are fitted as logarithms


def fit_site(observed, past, site):
    """observed: Series of daily water temperature, past: daily weather, site: row of data/sites.csv.

    Returns the fitted constants as a dictionary, or None if there are too few observations."""
    y = observed.reindex(past.index).to_numpy(dtype=float)
    used = np.flatnonzero(np.isfinite(y[fit.SPIN_UP:])) + fit.SPIN_UP
    if len(used) < MIN_OBSERVATIONS:
        return None
    doy, gamma, weather = day_of_year(past.index), bowen(site.elevation_m), as_array(past)
    theta = fit.fit(y, weather, doy, gamma, fit.prior(site.kind, past.ta.mean(), site.lake_depth_m))
    residual = y - simulate(theta, weather, doy, gamma)[0]
    residual[:fit.SPIN_UP] = np.nan
    size = errors.seasonal_size(residual, doy)
    share = errors.share_fast(residual / errors.size_on(size, doy))
    return dict(theta=theta, size=size * errors.INFLATION, share=share,
                observations=len(used), last_observation=f"{past.index[used[-1]]:%Y-%m-%d}")


def write(path, constants):
    rows = []
    for site, c in sorted(constants.items()):
        physical = c["theta"].copy()
        physical[LOGARITHMIC] = np.exp(physical[LOGARITHMIC])
        rows.append([site, c["observations"], c["last_observation"], *physical, c["share"], *c["size"]])
    pd.DataFrame(rows, columns=["site", "observations", "last_observation", *PHYSICAL, "share_fast", *SIZE]
                 ).to_csv(path, index=False, float_format="%.5g")


def read(path):
    out = {}
    for _, r in pd.read_csv(path).iterrows():
        theta = r[PHYSICAL].to_numpy(dtype=float)
        theta[LOGARITHMIC] = np.log(theta[LOGARITHMIC])
        out[r.site] = dict(theta=theta, size=r[SIZE].to_numpy(dtype=float), share=float(r.share_fast))
    return out
