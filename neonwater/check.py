"""Strict check of a finished forecast file. Returns a list of problems, empty if the file is good.

The official validator (neon4cast::forecast_output_validator) accepts more than
the rules say, e.g. it does not notice a wrong horizon; this check does.
"""
import pathlib
import re

import numpy as np
import pandas as pd

COLUMNS = ["project_id", "model_id", "datetime", "reference_datetime", "duration",
           "site_id", "family", "parameter", "variable", "prediction"]
FIXED = {"project_id": "neon4cast", "duration": "P1D", "variable": "temperature", "family": "ensemble"}
NAME = re.compile(r"aquatics-(\d{4}-\d{2}-\d{2})-([A-Za-z0-9_.]+)\.csv\.gz")
HORIZON = 35
MAX_MEMBERS = 500


def check(path, sites, min_sites=1):
    path = pathlib.Path(path)
    name = NAME.fullmatch(path.name)
    if not name:
        return [f"file name {path.name} is not aquatics-YYYY-MM-DD-model_id.csv.gz"]
    try:
        d = pd.read_csv(path)
    except (OSError, EOFError, ValueError) as e:
        return [f"file cannot be read: {e}"]
    if list(d.columns) != COLUMNS:
        return [f"columns are {list(d.columns)}, expected {COLUMNS}"]
    if d.empty:
        return ["file has no rows"]

    bad = []
    for column, value in {**FIXED, "model_id": name.group(2)}.items():
        if set(d[column]) != {value}:
            bad.append(f"{column} is not always {value}")
    if "example" in name.group(2):
        bad.append("a model_id with 'example' is not scored")
    form = "%Y-%m-%d %H:%M:%S"
    day = pd.to_datetime(d.datetime, format=form, errors="coerce")
    ref = pd.to_datetime(d.reference_datetime, format=form, errors="coerce")
    if day.isna().any() or ref.isna().any():
        return bad + ["a time is not written as YYYY-MM-DD HH:MM:SS"]
    if set(ref) != {pd.Timestamp(name.group(1))}:
        bad.append("reference_datetime differs from the date in the file name")
    lead = (day - ref) / pd.Timedelta(days=1)
    if set(lead) != set(range(1, HORIZON + 1)):
        bad.append(f"the forecast days are not exactly 1 to {HORIZON} days after the reference day")
    unknown = set(d.site_id) - set(sites)
    if unknown:
        bad.append(f"unknown sites {sorted(unknown)}")
    if d.site_id.nunique() < min_sites:
        bad.append(f"only {d.site_id.nunique()} sites, at least {min_sites} expected")
    if d.duplicated(["site_id", "datetime", "parameter"]).any():
        bad.append("a combination of site, day and member appears twice")
    members = d.parameter.nunique()
    if not 2 <= members <= MAX_MEMBERS:
        bad.append(f"{members} members, allowed are 2 to {MAX_MEMBERS}")
    if len(d) != d.site_id.nunique() * HORIZON * members:
        bad.append("some sites, days or members are missing")
    x = pd.to_numeric(d.prediction, errors="coerce")
    if not np.isfinite(x).all():
        bad.append("a prediction is missing or not a number")
    elif x.min() < -2 or x.max() > 45:
        bad.append(f"predictions from {x.min()} to {x.max()} degC are not plausible water temperatures")
    elif (x.groupby([d.site_id, d.datetime]).std() < 1e-3).any():
        bad.append("a forecast has no spread")
    return bad
