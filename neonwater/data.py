"""Public input data of the challenge: water temperature targets and NOAA GEFS weather.

Everything is read anonymously from the challenge's own storage.

stage 2: the 31 member, 35 day weather forecast of one start day, hourly, per site
stage 3: the past weather, i.e. the first hours of all GEFS runs joined together
"""
import datetime as dt
import io
import time
import urllib.request

import numpy as np
import pandas as pd
import pyarrow.fs as pafs
import pyarrow.parquet as pq

from .model import WEATHER, e_sat

ENDPOINT = "sdsc.osn.xsede.org"
BUCKET = "bio230014-bucket01"
GEFS = f"{BUCKET}/neon4cast-drivers/noaa/gefs-v12"
TARGETS = (f"https://{ENDPOINT}/{BUCKET}/challenges/targets/"
           "project_id=neon4cast/duration=P1D/aquatics-targets.csv.gz")

GEFS_NAMES = ["air_temperature", "relative_humidity",
              "surface_downwelling_longwave_flux_in_air", "surface_downwelling_shortwave_flux_in_air",
              "eastward_wind", "northward_wind"]
COLUMNS = ["parameter", "datetime", "variable", "prediction"]


class Missing(Exception):
    """An input file is not there or not usable."""


def storage():
    return pafs.S3FileSystem(anonymous=True, endpoint_override=ENDPOINT, region="us-east-1",
                             connect_timeout=10, request_timeout=60,
                             retry_strategy=pafs.AwsStandardS3RetryStrategy(max_attempts=4))


def read_targets(source=TARGETS, tries=4):
    """Daily mean water temperature, one column per site, one row per day (UTC)."""
    online = str(source).startswith("http")
    for k in range(tries):
        try:
            if online:
                with urllib.request.urlopen(source, timeout=60) as r:
                    raw = io.BytesIO(r.read())
            else:
                raw = source
            t = pd.read_csv(raw, compression="gzip", usecols=["site_id", "datetime", "variable", "observation"])
            break
        except (OSError, EOFError, ValueError) as e:
            if k == tries - 1 or not online:
                raise Missing(f"targets: {e}") from e
            time.sleep(5 * (k + 1))
    t = t[t.variable == "temperature"].dropna(subset=["observation"])
    if t.empty:
        raise Missing("targets: no water temperature in the file")
    t["datetime"] = pd.to_datetime(t["datetime"].str[:10])
    return t.pivot_table(index="datetime", columns="site_id", values="observation").asfreq("D")


def daily_means(table, members):
    """Daily means of the five weather quantities from hourly GEFS rows.

    members=True: one row per member and day; members=False: mean over all members."""
    d = table.to_pandas()
    d = d[d["variable"].isin(GEFS_NAMES)]
    x = d.pivot_table(index=["parameter", "datetime"], columns="variable", values="prediction")
    x = x.reindex(columns=GEFS_NAMES).dropna()
    ta = x["air_temperature"].to_numpy() - 273.15
    day = x.index.get_level_values("datetime").tz_localize(None).normalize()
    q = pd.DataFrame({
        "ta": ta,
        "ea": np.clip(x["relative_humidity"].to_numpy(), 0, 1) * e_sat(ta),
        "sw": x["surface_downwelling_shortwave_flux_in_air"].to_numpy(),
        "lw": x["surface_downwelling_longwave_flux_in_air"].to_numpy(),
        "u": np.hypot(x["eastward_wind"].to_numpy(), x["northward_wind"].to_numpy())})
    q["member"], q["day"] = x.index.get_level_values("parameter").astype(int), day
    g = q.groupby(["member", "day"])
    m = g.mean()[g.size() >= 20]                  # days with (almost) all hours
    return m if members else m.groupby("day").mean()


def read_forecast(site, start, s3=None):
    """Weather forecast that started at 00 UTC on `start`: DataFrame indexed by (member, day)."""
    path = f"{GEFS}/stage2/reference_datetime={start:%Y-%m-%d}/site_id={site}/part-0.parquet"
    try:
        with (s3 or storage()).open_input_file(path) as f:
            return daily_means(pq.read_table(f, columns=COLUMNS), members=True)
    except (OSError, ValueError, KeyError) as e:
        raise Missing(f"weather forecast {start:%Y-%m-%d} {site}: {e}") from e


def read_past(site, first, last, s3=None, tries=4, wait=10):
    """Past weather from day `first` to day `last`, daily means. Reads only the needed blocks of the file.

    The files are replaced every day. A file that cannot be read at that moment is tried again after a while."""
    for k in range(tries):
        try:
            return read_past_once(site, first, last, s3)
        except FileNotFoundError as e:
            raise Missing(f"past weather {site}: {e}") from e
        except (OSError, ValueError, KeyError, AttributeError) as e:
            if k == tries - 1:
                raise Missing(f"past weather {site}: {e}") from e
            time.sleep(wait * (k + 1))


def read_past_once(site, first, last, s3=None):
    path = f"{GEFS}/stage3/site_id={site}/part-0.parquet"
    lo = pd.Timestamp(first, tz="UTC")
    hi = pd.Timestamp(last, tz="UTC") + pd.Timedelta(days=1)
    with (s3 or storage()).open_input_file(path) as f:
        p = pq.ParquetFile(f, pre_buffer=True)            # reads the blocks in parallel
        col = {p.metadata.row_group(0).column(i).path_in_schema: i for i in range(p.metadata.num_columns)}
        wanted = []
        for i in range(p.metadata.num_row_groups):
            v = p.metadata.row_group(i).column(col["variable"]).statistics
            t = p.metadata.row_group(i).column(col["datetime"]).statistics
            if any(v.min <= n <= v.max for n in GEFS_NAMES) and t.max >= lo and t.min < hi:
                wanted.append(i)
        if not wanted:
            raise Missing(f"past weather {site}: nothing between {first} and {last}")
        m = daily_means(p.read_row_groups(wanted, columns=COLUMNS), members=False)
    return m[(m.index >= pd.Timestamp(first)) & (m.index <= pd.Timestamp(last))]


def as_array(frame):
    """(5, days) array in the order the model expects."""
    return frame[list(WEATHER)].to_numpy(dtype=float).T


def utc_today():
    return pd.Timestamp(dt.datetime.now(dt.timezone.utc).date())
