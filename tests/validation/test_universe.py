import hashlib
import io
import urllib.parse
import zipfile

import pandas as pd
import pytest

from validation import settings, universe
from validation.universe import ArchiveFile, classify, parse_klines


@pytest.mark.parametrize("sym,first,want", [
    ("BTCUSDT", "2017-08", "eligible"), ("BNBUSDT", "2017-11", "eligible"),
    ("ARBUSDT", "2023-03", "eligible"), ("JUPUSDT", "2024-01", "eligible"),
    ("SYRUPUSDT", "2025-05", "eligible"), ("BTCUPUSDT", "2020-05", "leveraged"),
    ("USDCUSDT", "2018-12", "pegged"), ("KGSTUSDT", "2025-12", "pegged"),
    ("WBTCUSDT", "2023-01", "wrapped"), ("PAXGUSDT", "2020-08", "wrapped"),
    ("AAPLBUSDT", "2026-01", "tokenised_stock")])
def test_classify(sym, first, want):
    assert classify(sym, first) == want


def test_parse_handles_ms_and_us():
    ms = b"1733011200000,1,2,0.5,1.5,10,1733097599999,15,3,4,5,0\n"
    us = b"1735689600000000,1,2,0.5,1.5,10,1735775999999999,15,3,4,5,0\n"
    assert parse_klines(ms).index[0] == pd.Timestamp("2024-12-01", tz="UTC")
    assert parse_klines(us).index[0] == pd.Timestamp("2025-01-01", tz="UTC")


def test_grid_and_gates():
    assert len(settings.GRID) == len(set(settings.GRID)) == 54
    assert settings.GATES == {"psr": .95, "dsr": .95, "pbo": .20, "is_mcpt_p": .01,
                              "wf_mcpt_p": .01, "cpcv_median_pf": 1.0, "wf_net_pf": 1.0}


def _zip(day: str, close: float) -> bytes:
    ms = int(pd.Timestamp(day, tz="UTC").timestamp() * 1000)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.csv", f"{ms},1,2,0.5,{close},10,{ms + 1},15,3,4,5,0\n")
    return buf.getvalue()


class FakeArchive:
    """Serves zips from memory in place of the bucket and records requests."""

    def __init__(self, monkeypatch):
        self.blobs, self.requests = {}, []
        monkeypatch.setattr(universe, "_get", self.get)
        monkeypatch.setattr(universe.time, "sleep", lambda s: None)

    def add(self, sym: str, month: str, close: float) -> ArchiveFile:
        key = f"{universe.PREFIX}{sym}/1d/{sym}-1d-{month}.zip"
        self.blobs[key] = _zip(month + "-01", close)
        return ArchiveFile(key, month, hashlib.md5(self.blobs[key]).hexdigest())

    def get(self, url: str) -> bytes:
        key = urllib.parse.unquote(url.removeprefix(universe.BASE_URL + "/"))
        self.requests.append(key)
        return self.blobs[key]


@pytest.fixture
def archive(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "KLINES_DIR", tmp_path)
    return FakeArchive(monkeypatch)


def test_download_writes_parquet_and_resumes(archive, tmp_path):
    sym = "币安USDT"
    jan = archive.add(sym, "2024-01", 1.5)
    assert universe.download({sym: [jan]}, workers=2) == tmp_path
    archive.requests.clear()
    universe.download({sym: [jan]})
    assert not archive.requests

    feb = archive.add(sym, "2024-02", 1.7)
    universe.download({sym: [jan, feb]})
    assert archive.requests == [feb.key]
    df = pd.read_parquet(tmp_path / f"{sym}.parquet")
    assert list(df.columns) == ["open", "high", "low", "close", "volume", "quote_volume"]
    assert list(df["close"]) == [1.5, 1.7]
    assert str(df.index.tz) == "UTC"
    assert not list(tmp_path.glob("*.tmp"))


def test_checksum_mismatch_is_a_visible_failure(archive, tmp_path):
    good = archive.add("GOODUSDT", "2024-01", 1.5)
    bad = archive.add("BADUSDT", "2024-01", 1.5)._replace(etag="0" * 32)
    with pytest.raises(universe.DownloadError) as err:
        universe.download({"GOODUSDT": [good], "BADUSDT": [bad]})
    assert list(err.value.failures) == ["BADUSDT"]
    assert "checksum" in err.value.failures["BADUSDT"]
    assert archive.requests.count(bad.key) == universe.ATTEMPTS
    assert (tmp_path / "GOODUSDT.parquet").exists()
    assert not (tmp_path / "BADUSDT.parquet").exists()
    assert "BADUSDT" not in universe.read_manifest()


def test_list_symbols_pages_and_drops_late_months(monkeypatch):
    def page(body, truncated="false"):
        return (f'<?xml version="1.0"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                f"<IsTruncated>{truncated}</IsTruncated>{body}</ListBucketResult>").encode()

    def prefix(name):
        return f"<CommonPrefixes><Prefix>{universe.PREFIX}{name}/</Prefix></CommonPrefixes>"

    def contents(month, ext="zip"):
        return (f"<Contents><Key>{universe.PREFIX}AUSDT/1d/AUSDT-1d-{month}.{ext}</Key>"
                f'<ETag>"abc"</ETag></Contents>')

    def get(url):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        if q["prefix"] == universe.PREFIX:
            if "marker" not in q:
                return page(prefix("AUSDT") + prefix("ABTC")
                            + f"<NextMarker>{universe.PREFIX}AUSDT/</NextMarker>", "true")
            return page(prefix("币安USDT"))
        if q["prefix"] == f"{universe.PREFIX}AUSDT/1d/":
            return page(contents("2026-11") + contents("2026-11", "zip.CHECKSUM") + contents("2026-12"))
        return page("")

    monkeypatch.setattr(universe, "_get", get)
    got = universe.list_symbols()
    assert sorted(got) == ["AUSDT", "币安USDT"]
    assert got["币安USDT"] == []
    assert got["AUSDT"] == [ArchiveFile(f"{universe.PREFIX}AUSDT/1d/AUSDT-1d-2026-11.zip",
                                        "2026-11", "abc")]
