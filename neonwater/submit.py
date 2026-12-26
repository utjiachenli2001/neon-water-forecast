"""Upload of one file to the submission folder of the challenge.

The challenge takes files by an anonymous PUT to an S3 folder; no key or account
is needed. This is what neon4cast::submit() does as well. The server looks at
new files every two hours and ignores a second file with the same name.
"""
import hashlib
import os
import pathlib
import time
import urllib.error
import urllib.request

URL = "https://s3-west.nrp-nautilus.io/submissions/"


def submit(path, today, url=URL, tries=4, wait=20):
    path = pathlib.Path(path)
    if os.environ.get("SUBMIT") != "true":
        raise RuntimeError("SUBMIT is not 'true': nothing was sent")
    if f"-{today:%Y-%m-%d}-" not in path.name:
        raise RuntimeError(f"{path.name} is not a forecast of today ({today:%Y-%m-%d}): nothing was sent")
    body = path.read_bytes()
    for k in range(tries):
        request = urllib.request.Request(url + path.name, data=body, method="PUT",
                                         headers={"Content-Type": "application/octet-stream"})
        try:
            with urllib.request.urlopen(request, timeout=120) as answer:
                tag = (answer.headers.get("ETag") or "").strip('"')
            break
        except urllib.error.HTTPError as e:
            if e.code < 500 or k == tries - 1:
                raise RuntimeError(f"upload refused: HTTP {e.code} {e.reason}") from e
        except OSError as e:
            if k == tries - 1:
                raise RuntimeError(f"upload failed: {e}") from e
        time.sleep(wait * (k + 1))
    if tag and "-" not in tag and tag != hashlib.md5(body).hexdigest():
        raise RuntimeError("the server stored other bytes than were sent")
    return f"sent {path.name} ({len(body) / 1e6:.1f} MB)"
