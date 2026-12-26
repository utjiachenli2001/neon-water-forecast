"""Step 2 of the hindcast: forecast all past reference dates and score them against the official baselines.

    python hindcast/2_run.py               (a few minutes on one processor core)

The constants are fitted ONCE, with the observations that were available on the
first date, and stay fixed for the whole year. That is stricter than the daily
operation, where they can be fitted again at any time. For every date the model
sees the observations up to the last one available on that date, the past
weather up to two days before the date and the weather forecast that had been
published by then. The truth is only used for the score.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from neonwater import constants as con  # noqa: E402
from neonwater import data  # noqa: E402
from neonwater.forecast import HORIZON, WINDOW, climatology, heat_balance, rng_for  # noqa: E402
from neonwater.scores import crps_ensemble, crps_normal  # noqa: E402

INPUTS, RESULTS = ROOT / "hindcast" / "inputs", ROOT / "hindcast" / "results"
DAY = pd.Timedelta(days=1)


def main():
    sites = pd.read_csv(ROOT / "data" / "sites.csv").set_index("site")
    targets = data.read_targets(INPUTS / "aquatics-targets.csv.gz")
    history = pd.read_parquet(ROOT / "data" / "past_weather.parquet")
    past = {s: w.drop(columns="site").asfreq("D").interpolate(limit=10) for s, w in history.groupby("site")}
    dates = pd.read_csv(RESULTS / "dates.csv", parse_dates=["reference", "weather_start"])
    known = pd.read_csv(RESULTS / "last_observations.csv", parse_dates=["reference", "last_observation"])
    known = known.set_index(["reference", "site"]).last_observation
    official = {}
    for m in ("climatology", "persistenceRW"):
        d = pd.read_parquet(INPUTS / f"official_{m}.parquet")
        official[m] = d.set_index(["reference_datetime", "site_id", "lead"])
    a = official["climatology"]
    a = a[a.sd > 0]
    difference = (crps_normal(a["mean"], a.sd, a.observation) - a.crps).abs()
    print(f"own CRPS formula against {len(a)} official climatology scores: largest difference {difference.max():.1e}")

    first = dates.reference.iloc[0]
    end = pd.read_csv(RESULTS / "last_observations_for_fit.csv", index_col="site", parse_dates=["last_observation"])
    fitted = {}
    for site, info in sites.iterrows():
        c = con.fit_site(targets[site].loc[:end.last_observation[site]], past[site].loc[:first - 2 * DAY], info)
        if c is not None:
            fitted[site] = c
    print(f"constants fitted for {len(fitted)} sites with the observations available on {first.date()}")

    rows = []
    for date in dates[dates.weather_start.notna()].itertuples():
        ref, start = date.reference, date.weather_start
        weather = pd.read_parquet(INPUTS / f"weather_{start:%Y-%m-%d}.parquet")
        for site, last in known.xs(ref, level="reference").items():
            observed = targets[site].loc[:last].dropna()
            rng = rng_for(ref, site)
            simple = climatology(ref, observed, rng_for(ref, site))
            if site in fitted:
                w = weather[weather.site == site].set_index(["member", "day"]).drop(columns="site")
                x = heat_balance(fitted[site], sites.elevation_m[site], ref,
                                 past[site].loc[ref - WINDOW * DAY:start - DAY], w, observed, rng)
                method = "heat balance"
            else:
                x, method = simple, "fallback"
            truth = targets[site].reindex(pd.date_range(ref + DAY, periods=HORIZON)).to_numpy()
            ok = np.isfinite(truth)
            if ok.any():
                score = crps_ensemble(x[ok], truth[ok])
                rank = (x[ok] < truth[ok][:, None]).mean(1)
                rows += [(ref, site, lead, method, (ref - last).days, *r) for lead, *r in zip(
                    np.flatnonzero(ok) + 1, truth[ok], x[ok].mean(1), x[ok].std(1), rank, score,
                    crps_ensemble(simple[ok], truth[ok]))]
        print(ref.date(), "done", flush=True)
    d = pd.DataFrame(rows, columns=["reference", "site", "lead", "method", "data_delay_days", "observation", "mean",
                                    "sd", "rank", "crps", "crps_fallback"])
    key = pd.MultiIndex.from_frame(d[["reference", "site", "lead"]])
    for m, o in official.items():
        d[f"crps_{m}"] = o.crps.reindex(key).to_numpy()
        gap = np.abs(o.observation.reindex(key).to_numpy() - d.observation)
        d.loc[gap > 0.01, f"crps_{m}"] = np.nan             # scored with another observation than today's file has
    d.round(4).to_csv(RESULTS / "scores.csv.gz", index=False, compression={"method": "gzip", "mtime": 1})


if __name__ == "__main__":
    main()
