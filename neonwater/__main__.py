"""python -m neonwater forecast | check FILE | submit FILE | refit"""
import argparse
import os
import pathlib
import sys

import numpy as np
import pandas as pd

from . import constants as con
from . import data
from .check import COLUMNS, FIXED, check
from .forecast import HORIZON, MAX_AGE, WINDOW, climatology, heat_balance, rng_for
from .submit import submit

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_ID = "heat_balance_relax"
SITES = ROOT / "data" / "sites.csv"
CONSTANTS = ROOT / "data" / "site_constants.csv"
PAST = ROOT / "data" / "past_weather.parquet"
MIN_SHARE = 0.5        # a run with fewer sites than this share is a failure
DAY = pd.Timedelta(days=1)


def warn(text):
    print(("::warning::" if os.environ.get("GITHUB_ACTIONS") else "WARNING ") + text, flush=True)


def fail(text):
    """Ends the program with exit status 1, so that the GitHub run turns red and shows the reason."""
    print(("::error::" if os.environ.get("GITHUB_ACTIONS") else "ERROR ") + text, flush=True)
    sys.exit(1)


def newest_weather(site, reference, s3):
    for age in range(1, MAX_AGE + 1):
        try:
            return data.read_forecast(site, reference - age * DAY, s3)
        except data.Missing as e:
            last = e
    raise last


def one_site(site, info, constants, observed, reference, s3):
    """Returns samples (35, members), method and note."""
    rng = rng_for(reference, site)
    note = "too few observations for a fit"
    if constants is not None:
        try:
            weather = newest_weather(site, reference, s3)
            start = weather.index.get_level_values("day").min()
            past = data.read_past(site, reference - WINDOW * DAY, start - DAY, s3)
            x = heat_balance(constants, info.elevation_m, reference, past, weather, observed, rng)
            return x, "heat balance", f"weather of {start:%Y-%m-%d}"
        except (data.Missing, ValueError) as e:
            note = str(e)
    try:
        return climatology(reference, observed, rng), "climatology", note
    except ValueError as e:
        return None, "none", f"{note}; {e}"


def official_format(samples, reference, model_id=MODEL_ID):
    """samples: dict site -> (35, members)."""
    parts = []
    days = pd.date_range(reference + DAY, periods=HORIZON).strftime("%Y-%m-%d %H:%M:%S")
    for site, x in samples.items():
        n = x.shape[1]
        parts.append(pd.DataFrame({
            "model_id": model_id, "datetime": np.repeat(days, n),
            "reference_datetime": f"{reference:%Y-%m-%d} 00:00:00",
            "site_id": site, "parameter": np.tile(np.arange(1, n + 1), HORIZON),
            "prediction": x.ravel().round(3), **FIXED}))
    return pd.concat(parts)[COLUMNS]


def forecast(out, reference, targets_source):
    sites = pd.read_csv(SITES).set_index("site")
    constants = con.read(CONSTANTS)
    try:
        targets = data.read_targets(targets_source)
    except data.Missing as e:
        warn(f"{e}. The heat balance runs without error correction.")
        targets = pd.DataFrame(index=pd.DatetimeIndex([]))
    s3 = data.storage()
    samples, report = {}, []
    for site, info in sites.iterrows():
        observed = targets[site] if site in targets else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        observed = observed[observed.index < reference].dropna()
        x, method, note = one_site(site, info, constants.get(site), observed, reference, s3)
        if x is not None:
            samples[site] = x
        last = f"{observed.index[-1]:%Y-%m-%d}" if len(observed) else ""
        report.append((site, method, last, note))
        print(*report[-1], sep="  ", flush=True)
        if len(report) == 5 and not any(r[1] == "heat balance" for r in report):
            fail(f"no weather for the first five sites ({note}). The storage of the challenge may be down or "
                 "its newest weather forecast is more than five days old. No file was written.")

    out.mkdir(parents=True, exist_ok=True)
    report = pd.DataFrame(report, columns=["site", "method", "last_observation", "note"])
    report.to_csv(out / "report.csv", index=False)
    counts = report.method.value_counts().to_dict()
    text = f"{reference:%Y-%m-%d}: " + ", ".join(f"{k} {v} sites" for k, v in counts.items())
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(f"### Water temperature forecast {text}\n\n| site | method | last observation | note |\n|---|---|---|---|\n")
            f.writelines(f"| {' | '.join(map(str, r))} |\n" for r in report.itertuples(index=False))
    other = report[report.method != "heat balance"]
    if len(other):
        warn("not from the heat balance: " + "; ".join(f"{r.site} ({r.method}): {r.note}" for r in other.itertuples()))
    if counts.get("heat balance", 0) < MIN_SHARE * len(sites):
        fail("fewer than half of the sites have a heat balance forecast. No file was written.")
    path = out / f"aquatics-{reference:%Y-%m-%d}-{MODEL_ID}.csv.gz"
    official_format(samples, reference).to_csv(path, index=False, compression={"method": "gzip", "mtime": 1})
    print("written", path)
    return path


def refit():
    """New constants from all observations. Extends the stored past weather first."""
    sites = pd.read_csv(SITES).set_index("site")
    targets, s3 = data.read_targets(), data.storage()
    old = pd.read_parquet(PAST)
    last, weather, constants = targets.index[-1], [], {}
    for site, info in sites.iterrows():
        w = old[old.site == site].drop(columns="site")
        if len(w) == 0 or w.index[-1] < last:
            first = w.index[-1] + DAY if len(w) else pd.Timestamp("2020-09-24")
            w = pd.concat([w, data.read_past(site, first, last, s3).astype("float32")])
        weather.append(w.assign(site=site))
        w = w.asfreq("D").interpolate(limit=10)
        c = con.fit_site(targets[site], w, info)
        if c is not None:
            constants[site] = c
        print(site, "fitted" if c is not None else "too few observations", flush=True)
    pd.concat(weather).to_parquet(PAST, compression="zstd")
    con.write(CONSTANTS, constants)


def main():
    p = argparse.ArgumentParser(prog="python -m neonwater")
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("forecast", help="write today's forecast file")
    f.add_argument("--out", type=pathlib.Path, default=pathlib.Path("out"))
    f.add_argument("--date", type=pd.Timestamp, default=None, help="other reference day, for tests")
    f.add_argument("--targets", default=data.TARGETS, help="address or file of the observations")
    for name, text in (("check", "check a forecast file"), ("submit", "check a file and send it to the challenge")):
        sub.add_parser(name, help=text).add_argument("file", type=pathlib.Path)
    sub.add_parser("refit", help="fit the constants of all sites again")
    a = p.parse_args()
    if a.command == "forecast":
        forecast(a.out, a.date if a.date is not None else data.utc_today(), a.targets)
    elif a.command == "refit":
        refit()
    else:
        problems = check(a.file, set(pd.read_csv(SITES).site))
        if problems:
            fail("; ".join(problems))
        print(f"{a.file.name}: format is correct")
        if a.command == "submit":
            try:
                print(submit(a.file, data.utc_today()))
            except RuntimeError as e:
                fail(str(e))


if __name__ == "__main__":
    main()
