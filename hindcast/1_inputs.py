"""Step 1 of the hindcast: collect what was really known on every past reference date.

    python hindcast/1_inputs.py            (about 1.2 GB of downloads, keeps about 45 MB)

* the official forecasts of the two baselines, as scored by the challenge
* the last observation that was available per date and site. The target file is
  overwritten every day and no old versions are kept, but the official
  persistence baseline starts at the last observation in the file and the spread
  of its 200 random walks grows with the square root of the days since then. Its
  archived forecasts therefore show where the data ended on that day.
* the newest weather forecast that already existed at 20:00 UTC of the date
  (time stamp of the archived file)
"""
import datetime as dt
import pathlib
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from neonwater import data  # noqa: E402
from neonwater.forecast import MAX_AGE  # noqa: E402

INPUTS = ROOT / "hindcast" / "inputs"
RESULTS = ROOT / "hindcast" / "results"
FIRST, STEP, COUNT = pd.Timestamp("2025-11-15"), 15, 24        # a year, every 15 days
SCORES = data.BUCKET + "/challenges/scores/bundled-parquet/project_id=neon4cast/duration=P1D/variable=temperature"


def official(model, s3):
    out = INPUTS / f"official_{model}.parquet"
    if not out.exists():
        since = pa.scalar(dt.datetime(2025, 9, 1, tzinfo=dt.timezone.utc), pa.timestamp("us", tz="UTC"))
        cols = ["reference_datetime", "site_id", "datetime", "pub_datetime", "observation", "crps", "mean", "sd"]
        with s3.open_input_file(f"{SCORES}/model_id={model}/data_0.parquet") as f:
            p = pq.ParquetFile(f)
            parts = []
            for i in range(p.metadata.num_row_groups):
                t = p.read_row_group(i, columns=cols)
                parts.append(t.filter(pc.greater_equal(t["reference_datetime"], since)))
        d = pa.concat_tables(parts).to_pandas()
        for c in ("reference_datetime", "datetime", "pub_datetime"):
            d[c] = d[c].dt.tz_localize(None)
        d = d.sort_values("pub_datetime").drop_duplicates(["reference_datetime", "site_id", "datetime"], keep="last")
        d["lead"] = (d.datetime - d.reference_datetime).dt.days
        d.drop(columns="pub_datetime").to_parquet(out)
    return pd.read_parquet(out)


def last_observations(persistence, targets):
    """Most likely last observation per date and site; it can only move forward in time."""
    rows = []
    for site, g in persistence.groupby("site_id"):
        full = targets[site].dropna()
        y = full[full.index >= "2022-01-01"]
        step = targets[site].diff()
        dates, fits = [], []
        for ref, x in g.groupby("reference_datetime"):
            if len(x) < 4:
                continue
            gap = (ref - y.index).days.to_numpy(dtype=float)
            var = float(step[step.index < ref].var()) * (np.clip(gap, 1, None)[None] + x.lead.to_numpy()[:, None])
            z2 = (x["mean"].to_numpy()[:, None] - y.to_numpy()[None]) ** 2 / (var / 200 + 0.02 ** 2)
            q = 199 * x["sd"].to_numpy()[:, None] ** 2 / var
            fit = 2 * (-0.5 * np.log(var) - 0.5 * np.minimum(z2, 60)).mean(0)
            fit += np.maximum(99.5 * np.log(q / 199) - 0.5 * (q - 199), -40).mean(0)
            dates.append(ref)
            fits.append(np.where(gap >= 1, fit, -1e9))
        best, back = fits[0], []
        for f in fits[1:]:
            top = np.maximum.accumulate(best)
            back.append(np.maximum.accumulate(np.where(best == top, np.arange(len(best)), 0)))
            best = top + f
        k = int(np.argmax(best))
        path = [k]
        for b in reversed(back):
            k = int(b[k])
            path.append(k)
        rows += [(d, site, y.index[k]) for d, k in zip(dates, reversed(path))]
    return pd.DataFrame(rows, columns=["reference", "site", "last_observation"])


def weather_start(reference, sites, s3):
    """Newest forecast start whose files were all written before 20:00 UTC of the reference date, or None."""
    deadline = reference.tz_localize("UTC") + pd.Timedelta(hours=20)
    for back in range(1, MAX_AGE + 1):
        start = reference - pd.Timedelta(days=back)
        info = s3.get_file_info([f"{data.GEFS}/stage2/reference_datetime={start:%Y-%m-%d}/site_id={s}/part-0.parquet"
                                 for s in sites])
        times = [i.mtime for i in info if i.type.name == "File"]
        if len(times) == len(sites) and pd.Timestamp(max(times)) <= deadline:
            return start, pd.Timestamp(max(times))
    return None, None


def main():
    INPUTS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    s3 = data.storage()
    targets_file = INPUTS / "aquatics-targets.csv.gz"
    if not targets_file.exists():
        data.urllib.request.urlretrieve(data.TARGETS, targets_file)
    targets = data.read_targets(targets_file)
    pers, clim = official("persistenceRW", s3), official("climatology", s3)

    # reference dates on which both official baselines exist
    both = sorted(set(pers.reference_datetime) & set(clim.reference_datetime))
    dates = [next(d for d in both if d >= FIRST + pd.Timedelta(days=STEP * i)) for i in range(COUNT)]
    sites = sorted(targets.columns)
    known = last_observations(pers, targets)
    # for the fit of the constants: the last state known on or before the first date; it can only have moved on since.
    # A site without any record is treated as if its data had been two years old.
    fit = known[known.reference <= dates[0]].groupby("site").last_observation.max()
    fit = fit.reindex(sites).fillna(dates[0] - pd.Timedelta(days=730))
    fit.rename_axis("site").to_csv(RESULTS / "last_observations_for_fit.csv")
    known = known[known.reference.isin(dates)].sort_values(["reference", "site"])
    known.to_csv(RESULTS / "last_observations.csv", index=False)

    log = []
    for d in dates:
        start, written = weather_start(d, sites, s3)
        if start is not None and not (INPUTS / f"weather_{start:%Y-%m-%d}.parquet").exists():
            parts = [data.read_forecast(s, start, s3).astype("float32").assign(site=s).reset_index() for s in sites]
            pd.concat(parts).to_parquet(INPUTS / f"weather_{start:%Y-%m-%d}.parquet")
        delay = (d - known[known.reference == d].last_observation).dt.days
        log.append((d.date(), start.date() if start is not None else "",
                    written.strftime("%Y-%m-%d %H:%M") if start is not None else "", len(delay), int(delay.median())))
        print(*log[-1], flush=True)
    pd.DataFrame(log, columns=["reference", "weather_start", "weather_written_utc", "sites", "median_data_delay_days"]
                 ).to_csv(RESULTS / "dates.csv", index=False)


if __name__ == "__main__":
    main()
