"""The daily run from the input files to the finished forecast file."""
import numpy as np
import pandas as pd
import pytest

from neonwater import __main__ as cli
from neonwater.check import check
from neonwater.forecast import climatology

from .conftest import DAY, TODAY


def methods(folder):
    return pd.read_csv(folder / "report.csv").set_index("site").method.to_dict()


def test_complete_run(world, tmp_path):
    path = cli.forecast(tmp_path / "out", TODAY, world.targets)
    assert path.name == "aquatics-2026-06-15-heat_balance_relax.csv.gz"
    assert check(path, world.sites) == []
    d = pd.read_csv(path)
    assert len(d) == 4 * 35 * 248
    assert methods(tmp_path / "out") == {"AAAA": "heat balance", "BBBB": "heat balance", "CCCC": "climatology",
                                         "DDDD": "heat balance"}
    assert d.datetime.min() == "2026-06-16 00:00:00" and d.datetime.max() == "2026-07-20 00:00:00"


def test_second_run_on_the_same_day_gives_the_same_file(world, tmp_path):
    a = cli.forecast(tmp_path / "a", TODAY, world.targets)
    b = cli.forecast(tmp_path / "b", TODAY, world.targets)
    assert a.name == b.name and a.read_bytes() == b.read_bytes()


def test_missing_target_file(world, tmp_path, capsys):
    path = cli.forecast(tmp_path / "out", TODAY, tmp_path / "not_there.csv.gz")
    assert check(path, world.sites) == []
    assert "without error correction" in capsys.readouterr().out
    assert methods(tmp_path / "out") == {"AAAA": "heat balance", "BBBB": "heat balance", "CCCC": "none",
                                         "DDDD": "heat balance"}


def test_observations_end_months_ago(world, tmp_path):
    t = pd.read_csv(world.targets)
    old = tmp_path / "old.csv.gz"
    t[t.datetime < "2026-01-10"].to_csv(old, index=False)
    path = cli.forecast(tmp_path / "out", TODAY, old)
    assert check(path, world.sites) == []
    assert methods(tmp_path / "out")["AAAA"] == "heat balance"


def test_newest_weather_forecast_missing(world, tmp_path):
    world.missing = {(s, TODAY - DAY) for s in world.sites}
    path = cli.forecast(tmp_path / "out", TODAY, world.targets)
    assert check(path, world.sites) == []
    assert "weather of 2026-06-13" in (tmp_path / "out" / "report.csv").read_text()


def test_weather_of_one_site_missing(world, tmp_path, capsys):
    world.missing = {"BBBB"}
    path = cli.forecast(tmp_path / "out", TODAY, world.targets)
    assert check(path, world.sites) == []
    assert methods(tmp_path / "out")["BBBB"] == "climatology"
    assert "WARNING not from the heat balance: BBBB" in capsys.readouterr().out


def test_past_weather_is_late(world, tmp_path):
    world.lag = 4                                        # a short hole is closed with the last known day
    cli.forecast(tmp_path / "a", TODAY, world.targets)
    assert methods(tmp_path / "a")["AAAA"] == "heat balance"
    world.lag = 20                                       # a long one is not
    with pytest.raises(SystemExit):
        cli.forecast(tmp_path / "b", TODAY, world.targets)
    assert "hole" in (tmp_path / "b" / "report.csv").read_text()


def test_missing_and_short_weather_members_are_replaced(world, tmp_path):
    world.short = {3: 0, 7: 16}                          # member 3 is not there, member 7 ends after 16 days
    path = cli.forecast(tmp_path / "out", TODAY, world.targets)
    assert check(path, world.sites) == []
    assert pd.read_csv(path).groupby("site_id").parameter.nunique().eq(248).all()


def test_fallback_for_a_lake_without_winter_observations():
    days = pd.date_range("2022-01-01", "2025-12-31")
    summer = pd.Series(4 + 18 * np.sin(np.pi * (days.day_of_year - 105) / 213), index=days)
    summer = summer[(days.day_of_year >= 105) & (days.day_of_year <= 318)]        # 15 April to 14 November, 4 degC at both ends
    rng = np.random.default_rng(0)
    january = climatology(pd.Timestamp("2026-01-10"), summer, rng).mean(1)
    assert january.min() > 3 and january.max() < 8
    july = climatology(pd.Timestamp("2026-07-10"), summer, rng).mean(1)
    assert july.min() > 18 and july.max() < 22.5
    with pytest.raises(ValueError):
        climatology(pd.Timestamp("2026-01-10"), summer.iloc[:20], rng)


def test_no_weather_at_all_stops_the_run(world, tmp_path, capsys):
    world.missing = set(world.sites)
    with pytest.raises(SystemExit) as e:
        cli.forecast(tmp_path / "out", TODAY, world.targets)
    assert e.value.code == 1 and "ERROR" in capsys.readouterr().out
    assert not list((tmp_path / "out").glob("*.csv.gz"))


def test_command_line_ends_with_an_error_for_a_bad_file_and_without_the_switch(world, tmp_path, monkeypatch, capsys):
    good = cli.forecast(tmp_path / "out", TODAY, world.targets)
    bad = tmp_path / good.name
    pd.read_csv(good).iloc[1:].to_csv(bad, index=False)
    for command, file, text in (("check", bad, "are missing"), ("submit", bad, "are missing"), ("submit", good, "nothing was sent")):
        monkeypatch.setattr("sys.argv", ["neonwater", command, str(file)])
        with pytest.raises(SystemExit) as e:
            cli.main()
        assert e.value.code == 1 and text in capsys.readouterr().out


def test_observations_from_the_reference_day_on_are_not_used(world, tmp_path):
    a = cli.forecast(tmp_path / "a", TODAY, world.targets)
    t = pd.read_csv(world.targets)
    future = [dict(site_id=s, datetime=f"{TODAY + k * DAY:%Y-%m-%d}T00:00:00Z", variable="temperature", observation=39.0)
              for s in world.sites for k in range(10)]
    more = tmp_path / "more.csv.gz"
    pd.concat([t, pd.DataFrame(future)]).to_csv(more, index=False)
    b = cli.forecast(tmp_path / "b", TODAY, more)
    assert a.read_bytes() == b.read_bytes()


def test_recent_observations_pull_the_forecast(world, tmp_path):
    a = pd.read_csv(cli.forecast(tmp_path / "a", TODAY, world.targets))
    t = pd.read_csv(world.targets)
    recent = (t.datetime >= "2026-06-01") & (t.site_id == "AAAA")
    t.loc[recent, "observation"] += 1.0
    warm = tmp_path / "warm.csv.gz"
    t.to_csv(warm, index=False)
    b = pd.read_csv(cli.forecast(tmp_path / "b", TODAY, warm))
    change = (b.prediction - a.prediction)[a.site_id == "AAAA"].groupby(a.datetime).mean()
    assert 0.1 < change.iloc[0] < 1.0 and abs(change.iloc[-1]) < 0.5 * change.iloc[0]


@pytest.mark.parametrize("missing", [5, 17, 18])
def test_weather_threshold_uses_the_whole_network(world, tmp_path, monkeypatch, missing):
    sites = pd.read_csv(cli.ROOT / "data" / "sites.csv")
    assert len(sites) == 34
    unavailable = set(sites.site.iloc[:missing])
    sites.to_csv(tmp_path / "sites.csv", index=False)
    monkeypatch.setattr(cli, "SITES", tmp_path / "sites.csv")

    def sample(site, *args):
        method = "climatology" if site in unavailable else "heat balance"
        return np.tile([9., 11.], (35, 1)), method, "local test"

    monkeypatch.setattr(cli, "one_site", sample)
    out = tmp_path / "out"
    if missing == 18:
        with pytest.raises(SystemExit):
            cli.forecast(out, TODAY, world.targets)
        assert not list(out.glob("*.csv.gz"))
    else:
        path = cli.forecast(out, TODAY, world.targets)
        assert check(path, set(sites.site)) == []
    report = methods(out)
    assert len(report) == 34
    assert {s for s, m in report.items() if m == "climatology"} == unavailable
