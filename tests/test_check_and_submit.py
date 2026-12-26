"""Own format check and upload. The upload goes to a small server on this computer, never to the challenge."""
import http.server
import threading

import numpy as np
import pandas as pd
import pytest

from neonwater import __main__ as cli
from neonwater.check import check
from neonwater.submit import submit

TODAY = pd.Timestamp("2026-06-15")
NAME = "aquatics-2026-06-15-heat_balance_relax.csv.gz"


@pytest.fixture
def good():
    rng = np.random.default_rng(0)
    return cli.official_format({s: 15 + rng.standard_normal((35, 10)) for s in ("ARIK", "BARC")}, TODAY)


def problems(d, folder, name=NAME):
    d.to_csv(folder / name, index=False)
    return " ".join(check(folder / name, {"ARIK", "BARC"}))


def test_good_file(good, tmp_path):
    assert problems(good, tmp_path) == ""


def test_wrong_files_are_found(good, tmp_path):
    late = good.assign(datetime=(pd.to_datetime(good.datetime) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d %H:%M:%S"))
    cases = {
        "1 to 35 days": late,
        "family": good.assign(family=["normal"] + ["ensemble"] * (len(good) - 1)),
        "missing or not a number": good.assign(prediction=good.prediction.where(good.index != 3)),
        "not plausible": good.assign(prediction=good.prediction + 273.15),
        "twice": pd.concat([good, good.iloc[:1]]),
        "are missing": good.iloc[1:],
        "unknown sites": good.assign(site_id=good.site_id.replace("ARIK", "XXXX")),
        "columns": good.drop(columns="duration"),
        "no spread": good.assign(prediction=12.0),
        "model_id": good.assign(model_id="other"),
        "written as": good.assign(datetime=good.datetime.str[:10]),
        "no rows": good.iloc[:0],
    }
    for text, d in cases.items():
        assert text in problems(d, tmp_path), text
    assert "file name" in problems(good, tmp_path, "aquatics-2026-06-15-heat-balance.csv.gz")
    assert "differs from the date" in problems(good, tmp_path, NAME.replace("06-15", "06-16"))
    (tmp_path / NAME).write_bytes(b"broken")
    assert "cannot be read" in check(tmp_path / NAME, {"ARIK"})[0]


@pytest.fixture
def server():
    got = []

    class Handler(http.server.BaseHTTPRequestHandler):
        status = 200

        def do_PUT(self):
            got.append((self.path, self.rfile.read(int(self.headers["Content-Length"])), dict(self.headers)))
            self.send_response(Handler.status)
            self.end_headers()

        def log_message(self, *a):
            pass

    s = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}/submissions/", got, Handler
    s.shutdown()


def test_nothing_is_sent_unless_submit_is_true(server, tmp_path, monkeypatch):
    url, got, _ = server
    (tmp_path / NAME).write_bytes(b"x")
    for value in (None, "", "false", "True", "1"):
        monkeypatch.delenv("SUBMIT", raising=False)
        if value is not None:
            monkeypatch.setenv("SUBMIT", value)
        with pytest.raises(RuntimeError, match="nothing was sent"):
            submit(tmp_path / NAME, TODAY, url)
    assert got == []


def test_upload_and_second_upload_on_the_same_day(server, tmp_path, monkeypatch):
    url, got, _ = server
    monkeypatch.setenv("SUBMIT", "true")
    (tmp_path / NAME).write_bytes(b"content")
    submit(tmp_path / NAME, TODAY, url)
    submit(tmp_path / NAME, TODAY, url)
    assert [g[0] for g in got] == ["/submissions/" + NAME] * 2          # same name: the challenge takes the first one
    assert got[0][1] == got[1][1] == b"content"
    assert "Authorization" not in got[0][2]


def test_old_file_and_refusal_are_errors(server, tmp_path, monkeypatch):
    url, got, handler = server
    monkeypatch.setenv("SUBMIT", "true")
    (tmp_path / NAME).write_bytes(b"content")
    with pytest.raises(RuntimeError, match="not a forecast of today"):
        submit(tmp_path / NAME, TODAY + pd.Timedelta(days=1), url)
    assert got == []
    handler.status = 403
    with pytest.raises(RuntimeError, match="403"):
        submit(tmp_path / NAME, TODAY, url)
    handler.status = 503
    with pytest.raises(RuntimeError, match="503"):
        submit(tmp_path / NAME, TODAY, url, tries=2, wait=0)
    assert len(got) == 3
