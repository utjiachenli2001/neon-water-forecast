"""Reading of the challenge's files, tried on small files in the same layout."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pytest

from neonwater import data
from neonwater.model import e_sat

VALUES = {"air_temperature": 283.15, "relative_humidity": 0.5, "surface_downwelling_longwave_flux_in_air": 300.0,
          "surface_downwelling_shortwave_flux_in_air": 150.0, "eastward_wind": 3.0, "northward_wind": -4.0,
          "precipitation_flux": 0.0}


def hourly(first, hours, members=2):
    t = pd.date_range(first, periods=hours, freq="h", tz="UTC")
    return pd.concat([pd.DataFrame({"parameter": m, "datetime": t, "variable": v, "prediction": x + (m if v == "air_temperature" else 0.0),
                                    "family": "ensemble"}) for v, x in VALUES.items() for m in range(members)])


@pytest.fixture
def bucket(tmp_path):
    def put(path, frames):
        file = tmp_path / data.GEFS / path
        file.parent.mkdir(parents=True)
        schema = pa.Schema.from_pandas(frames[0], preserve_index=False)
        with pq.ParquetWriter(file, schema) as w:
            for f in frames:
                w.write_table(pa.Table.from_pandas(f, schema=schema, preserve_index=False))
    put("stage2/reference_datetime=2026-06-14/site_id=AAAA/part-0.parquet", [hourly("2026-06-14", 35 * 24 + 1)])
    long = hourly("2026-01-01", 24 * 150)
    put("stage3/site_id=AAAA/part-0.parquet",
        [g for _, g in long.groupby(["variable", long.datetime.dt.month])])
    return pafs.SubTreeFileSystem(str(tmp_path), pafs.LocalFileSystem())


def test_weather_forecast(bucket):
    w = data.read_forecast("AAAA", pd.Timestamp("2026-06-14"), bucket)
    assert w.shape == (2 * 35, 5)                        # the single hour of the 36th day is no complete day
    one = w.loc[(1, pd.Timestamp("2026-06-20"))]
    assert one.ta == pytest.approx(11.0)
    assert one.ea == pytest.approx(0.5 * e_sat(11.0))
    assert one.u == pytest.approx(5.0)


def test_past_weather_reads_only_the_period(bucket):
    w = data.read_past("AAAA", pd.Timestamp("2026-03-20"), pd.Timestamp("2026-04-10"), bucket)
    assert list(w.index) == list(pd.date_range("2026-03-20", "2026-04-10"))
    assert w.ta.to_numpy() == pytest.approx(np.full(22, 10.5))      # mean of both members


def test_missing_files_are_reported(bucket, tmp_path):
    with pytest.raises(data.Missing):
        data.read_forecast("AAAA", pd.Timestamp("2026-06-15"), bucket)
    with pytest.raises(data.Missing):
        data.read_past("BBBB", pd.Timestamp("2026-03-20"), pd.Timestamp("2026-04-10"), bucket)
    with pytest.raises(data.Missing):
        data.read_past("AAAA", pd.Timestamp("2027-03-20"), pd.Timestamp("2027-04-10"), bucket)
    with pytest.raises(data.Missing):
        data.read_targets(tmp_path / "nothing.csv.gz")


def test_unreadable_past_weather_is_tried_again(bucket, monkeypatch):
    real, calls = data.read_past_once, []

    def broken_twice(*arguments):
        calls.append(1)
        if len(calls) < 3:
            raise OSError("the file is being replaced")
        return real(*arguments)

    monkeypatch.setattr(data, "read_past_once", broken_twice)
    period = pd.Timestamp("2026-03-20"), pd.Timestamp("2026-04-10")
    assert len(data.read_past("AAAA", *period, bucket, wait=0)) == 22 and len(calls) == 3
    calls.clear()
    with pytest.raises(data.Missing):
        data.read_past("AAAA", *period, bucket, tries=2, wait=0)
    assert len(calls) == 2


def test_targets(tmp_path):
    f = tmp_path / "t.csv.gz"
    pd.DataFrame({"project_id": "neon4cast", "site_id": ["AAAA", "AAAA", "BBBB", "AAAA"],
                  "datetime": ["2026-01-01T00:00:00Z", "2026-01-03T00:00:00Z", "2026-01-02T00:00:00Z", "2026-01-02T00:00:00Z"],
                  "duration": "P1D", "variable": ["temperature", "temperature", "temperature", "oxygen"],
                  "observation": [4.0, 5.0, np.nan, 9.0]}).to_csv(f, index=False)
    t = data.read_targets(f)
    assert list(t.columns) == ["AAAA"]
    assert t.AAAA.isna().tolist() == [False, True, False]
