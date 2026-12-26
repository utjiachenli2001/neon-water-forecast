"""An artificial world with four sites, so that all tests run without a network."""
import numpy as np
import pandas as pd
import pytest

from neonwater import __main__ as cli
from neonwater import constants as con
from neonwater import data
from neonwater.model import e_sat

TODAY = pd.Timestamp("2026-06-15")
DAY = pd.Timedelta(days=1)
SITES = pd.DataFrame({"site": ["AAAA", "BBBB", "CCCC", "DDDD"],
                      "kind": ["Lake", "Wadeable Stream", "Wadeable Stream", "Non-wadeable River"],
                      "elevation_m": [100.0, 900.0, 300.0, 20.0], "lake_depth_m": [3.0, np.nan, np.nan, np.nan]})


def weather(days, shift=0.0):
    season = -np.cos(2 * np.pi * (pd.DatetimeIndex(days).day_of_year.to_numpy() - 20) / 365.25)
    ta = 10 + 12 * season + shift
    return pd.DataFrame({"ta": ta, "ea": 0.7 * e_sat(ta), "sw": 170 + 100 * season, "lw": 300 + 50 * season,
                         "u": 2.0}, index=pd.DatetimeIndex(days, name="day"))


class World:
    """Stands in for the storage of the challenge; `missing` lists the files that do not exist."""

    def __init__(self):
        self.missing = set()          # (site, start) or site
        self.lag = 0                  # days by which the past weather is late
        self.short = {}               # member -> number of days, for incomplete members

    def read_forecast(self, site, start, s3=None):
        if site in self.missing or (site, start) in self.missing:
            raise data.Missing(f"weather forecast {start:%Y-%m-%d} {site}: not there")
        return pd.concat({m: weather(pd.date_range(start, periods=n), 0.2 * (m - 15))
                          for m in range(31) if (n := self.short.get(m, 35))}, names=["member", "day"])

    def read_past(self, site, first, last, s3=None):
        assert last < TODAY
        return weather(pd.date_range(first, last - self.lag * DAY))


@pytest.fixture(scope="session")
def files(tmp_path_factory):
    """Site list, observations and fitted constants of the artificial world."""
    folder = tmp_path_factory.mktemp("world")
    SITES.to_csv(folder / "sites.csv", index=False)
    days = pd.date_range("2024-01-01", TODAY - 4 * DAY)
    rng = np.random.default_rng(5)
    season = weather(days).ta.to_numpy()
    y = pd.DataFrame({s: np.maximum(0.7 * season + 3 + k + 0.5 * rng.standard_normal(len(days)), 0)
                      for k, s in enumerate(SITES.site)}, index=days)
    y.loc[days[:-40], "CCCC"] = np.nan                                  # 40 observations only
    long = y.rename_axis("datetime").reset_index().melt("datetime", var_name="site_id", value_name="observation")
    long["datetime"] = long.datetime.dt.strftime("%Y-%m-%dT00:00:00Z")
    long["variable"] = "temperature"
    pd.concat([long, long.assign(variable="oxygen", observation=99.0)]).to_csv(folder / "targets.csv.gz", index=False)
    fitted = {s.site: con.fit_site(y[s.site], weather(days), s) for s in SITES.itertuples()}
    assert fitted["CCCC"] is None
    con.write(folder / "constants.csv", {k: v for k, v in fitted.items() if v})
    return folder


@pytest.fixture
def world(files, monkeypatch):
    w = World()
    w.targets, w.sites = files / "targets.csv.gz", set(SITES.site)
    monkeypatch.setattr(data, "storage", lambda: None)
    monkeypatch.setattr(data, "read_forecast", w.read_forecast)
    monkeypatch.setattr(data, "read_past", w.read_past)
    monkeypatch.setattr(cli, "SITES", files / "sites.csv")
    monkeypatch.setattr(cli, "CONSTANTS", files / "constants.csv")
    for name in ("GITHUB_STEP_SUMMARY", "GITHUB_ACTIONS", "SUBMIT"):
        monkeypatch.delenv(name, raising=False)
    return w
