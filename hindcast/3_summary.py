"""Step 3 of the hindcast: tables from results/scores.csv.gz.      python hindcast/3_summary.py

All numbers use only those combinations of date, site and lead time for which
the challenge has scored both of its baselines. Unit degC, lower is better.
"""
import pathlib

import numpy as np
import pandas as pd

RESULTS = pathlib.Path(__file__).resolve().parent / "results"
OURS, CLIM, PERS, FALL = "heat balance", "climatology", "persistence", "own fallback"
GROUPS = [0, 3, 7, 14, 21, 28, 34]        # day 35 has no score of the persistence baseline
LABELS = ["1-3", "4-7", "8-14", "15-21", "22-28", "29-34"]


def table(d, by):
    g = d.groupby(by, observed=True)
    t = g[[OURS, CLIM, PERS, FALL]].mean()
    t["better than climatology"] = 1 - t[OURS] / t[CLIM]
    t["better than persistence"] = 1 - t[OURS] / t[PERS]
    t["forecasts"] = g.size()
    return t


def interval(d, n=2000, block=2):
    """90 % interval of the relative gain over climatology; blocks of neighbouring dates are drawn."""
    s = d.groupby("reference")[[OURS, CLIM]].sum().to_numpy()
    rng, k = np.random.default_rng(0), len(s)
    first = rng.integers(0, k, (n, int(np.ceil(k / block))))
    pick = ((first[:, :, None] + np.arange(block)) % k).reshape(n, -1)[:, :k]
    total = s[pick].sum(1)
    return np.quantile(1 - total[:, 0] / total[:, 1], [0.05, 0.95])


def show(title, t, **kw):
    print(f"\n## {title}\n")
    t = t.reset_index()
    print("| " + " | ".join(map(str, t.columns)) + " |\n|" + "---|" * t.shape[1])
    for r in t.itertuples(index=False):
        print("| " + " | ".join(
            f"{v:+.0%}" if str(c).startswith("better") else f"{v:.0%}" if str(c).endswith("interval") else
            f"{v:.2f}" if isinstance(v, float) else str(v.date()) if isinstance(v, pd.Timestamp) else str(v)
            for c, v in zip(t.columns, r)) + " |")


def main():
    everything = pd.read_csv(RESULTS / "scores.csv.gz", parse_dates=["reference"])
    everything = everything.rename(columns={"crps": OURS, "crps_climatology": CLIM, "crps_persistenceRW": PERS,
                                            "crps_fallback": FALL})
    d = everything.dropna(subset=[CLIM, PERS]).copy()
    d["days ahead"] = pd.cut(d.lead, GROUPS, labels=LABELS)
    d["age of the data"] = pd.cut(d.data_delay_days, [0, 14, 60, 400], labels=["up to 14 days", "15-60 days", "over 60 days"])
    print(f"{d.reference.nunique()} dates, {d.site.nunique()} sites, {len(d)} scored daily forecasts "
          f"({len(everything) - len(d)} left out because a baseline was not scored); "
          f"methods {d.method.value_counts().to_dict()}")
    total = table(d.assign(all="all"), "all")
    lo, hi = interval(d)
    show(f"All (gain over climatology, 90 % interval {lo:+.0%} to {hi:+.0%})", total)

    lead = table(d, "days ahead")
    g = d.groupby("days ahead", observed=True)
    lead["in 80 % interval"] = g["rank"].apply(lambda r: r.between(0.1, 0.9).mean())
    lead["gain 5-95 %"] = ["{:+.0%} to {:+.0%}".format(*interval(x)) for _, x in g]
    show("Lead time", lead)
    show("Lead time and age of the newest observation",
         table(d, ["age of the data", "days ahead"])[[OURS, CLIM, PERS, "better than climatology", "forecasts"]])
    site = table(d, "site").sort_values("better than climatology")
    show("Sites", site)
    date = table(d, "reference")
    show("Reference dates", date)
    print(f"\nworse than climatology: {(site[OURS] > site[CLIM]).sum()} of {len(site)} sites, "
          f"{(date[OURS] > date[CLIM]).sum()} of {len(date)} dates")
    e = d.observation - d["mean"]
    print(f"mean error (observation - forecast) {e.mean():+.2f} degC, by lead time "
          f"{e.groupby(d['days ahead'], observed=True).mean().round(2).to_dict()}")
    table(d, "lead").round(4).to_csv(RESULTS / "crps_by_lead.csv")
    site.round(4).to_csv(RESULTS / "crps_by_site.csv")
    date.round(4).to_csv(RESULTS / "crps_by_date.csv")


if __name__ == "__main__":
    main()
