"""Binance Data Vision archive: listing, exclusions and cached download.

`python -m validation.universe` downloads the daily bars of every eligible
USDT spot pair, delisted ones included.
"""

import hashlib
import http.client
import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from validation import settings

# The bucket behind data.binance.vision, addressed directly.
BASE_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
PREFIX = "data/spot/monthly/klines/"
XMLNS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
ATTEMPTS = 5
TIMEOUT = 60

LEVERAGED_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR")
NOT_LEVERAGED = {"JUP", "SYRUP"}
PEGGED = set("AEUR AUD BFUSD BKRW BUSD DAI EUR EURI FDUSD GBP KGST PAX RLUSD RWUSD SUSD "
             "TUSD U USD1 USDC USDE USDP USDS USDSB USDSOLD UST USTC XUSD".split())
WRAPPED = {"WBTC", "WBETH", "BNSOL", "PAXG", "XAUT"}
TOKENISED_FROM = "2026-01"


class ArchiveFile(NamedTuple):
    key: str
    month: str      # YYYY-MM
    etag: str       # MD5 of the zip


class DownloadError(RuntimeError):
    """Some symbols could not be downloaded; `failures` maps symbol to reason."""

    def __init__(self, failures: dict[str, str]):
        self.failures = failures
        lines = "\n".join(f"  {s}: {why}" for s, why in sorted(failures.items()))
        super().__init__(f"{len(failures)} symbol(s) failed:\n{lines}")


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=TIMEOUT) as response:
        return response.read()


def _fetch(url: str, md5: str | None = None) -> bytes:
    """GET with retries; with `md5`, a wrong checksum counts as a failed attempt."""
    for attempt in range(ATTEMPTS):
        try:
            data = _get(url)
            if md5 is not None and hashlib.md5(data).hexdigest() != md5:
                raise OSError(f"checksum mismatch for {url}")
            return data
        except (OSError, http.client.HTTPException):
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(2 ** attempt)


def _list(prefix: str) -> tuple[list[str], list[tuple[str, str]]]:
    """One level of the bucket under `prefix`: sub-prefixes and (key, etag) pairs."""
    prefixes, files, marker = [], [], ""
    while True:
        query = {"delimiter": "/", "prefix": prefix}
        if marker:
            query["marker"] = marker
        root = ET.fromstring(_fetch(f"{BASE_URL}?{urllib.parse.urlencode(query)}"))
        page_prefixes = [e.findtext(f"{XMLNS}Prefix") for e in root.iter(f"{XMLNS}CommonPrefixes")]
        page_files = [(e.findtext(f"{XMLNS}Key"), e.findtext(f"{XMLNS}ETag").strip('"'))
                      for e in root.iter(f"{XMLNS}Contents")]
        prefixes += page_prefixes
        files += page_files
        if root.findtext(f"{XMLNS}IsTruncated") != "true":
            return prefixes, files
        marker = root.findtext(f"{XMLNS}NextMarker") or page_files[-1][0]


def _monthly_files(symbol: str) -> list[ArchiveFile]:
    """Daily-bar zips of one symbol up to DATA_END, oldest first."""
    _, listed = _list(f"{PREFIX}{symbol}/1d/")
    files = [ArchiveFile(key, key[-len("YYYY-MM.zip"):-len(".zip")], etag)
             for key, etag in listed if key.endswith(".zip")]
    return sorted((f for f in files if f.month <= settings.DATA_END[:7]), key=lambda f: f.month)


def list_symbols(workers: int = 48) -> dict[str, list[ArchiveFile]]:
    """Every USDT spot symbol in the archive; a symbol without daily files maps to []."""
    prefixes, _ = _list(PREFIX)
    symbols = [p.rstrip("/").rsplit("/", 1)[-1] for p in prefixes]
    symbols = [s for s in symbols if s.endswith(settings.QUOTE_ASSET)]
    with ThreadPoolExecutor(workers) as pool:
        return dict(zip(symbols, pool.map(_monthly_files, symbols)))


def classify(symbol: str, first_month: str) -> str:
    """Return `eligible` or the reason the pair is left out of the universe."""
    base = symbol.removesuffix(settings.QUOTE_ASSET)
    if base.endswith(LEVERAGED_SUFFIXES) and base not in NOT_LEVERAGED:
        return "leveraged"
    if base in PEGGED:
        return "pegged"
    if base in WRAPPED:
        return "wrapped"
    if base.endswith("B") and first_month >= TOKENISED_FROM:
        return "tokenised_stock"
    return "eligible"


def parse_klines(raw: bytes) -> pd.DataFrame:
    """Headerless kline CSV to daily bars indexed by UTC date."""
    csv = pd.read_csv(io.BytesIO(raw), header=None, usecols=[0, 1, 2, 3, 4, 5, 7])
    csv.columns = ["time", "open", "high", "low", "close", "volume", "quote_volume"]
    # Open times are milliseconds up to 2024 and microseconds from 2025.
    stamp = csv.pop("time").to_numpy(np.int64)
    ms = np.where(stamp >= 10 ** 14, stamp // 1000, stamp)
    csv.index = pd.DatetimeIndex(pd.to_datetime(ms, unit="ms", utc=True), name="date").normalize()
    return csv.astype(np.float64)


def _read_zip(data: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        (name,) = archive.namelist()
        return archive.read(name).rstrip(b"\n") + b"\n"


def _manifest_path() -> Path:
    return settings.KLINES_DIR / "manifest.json"


def read_manifest() -> dict[str, dict[str, str]]:
    """What is already cached: symbol -> {archive key: etag}."""
    path = _manifest_path()
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_atomically(path: Path, write) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def _update_symbol(symbol: str, files: list[ArchiveFile], done: dict[str, str]) -> dict[str, str]:
    """Add the files not yet in `done` to the symbol's parquet; return its manifest entry."""
    path = settings.KLINES_DIR / f"{symbol}.parquet"
    if not path.exists():
        done = {}
    new = [f for f in files if done.get(f.key) != f.etag]
    if not new:
        return done
    raw = b"".join(_read_zip(_fetch(f"{BASE_URL}/{urllib.parse.quote(f.key)}", f.etag))
                   for f in new)
    bars = parse_klines(raw)
    if done:
        bars = pd.concat([pd.read_parquet(path), bars])
    bars = bars[~bars.index.duplicated(keep="last")].sort_index()
    _write_atomically(path, bars.to_parquet)
    return {**done, **{f.key: f.etag for f in new}}


def download(symbols: dict[str, list[ArchiveFile]], workers: int = 48) -> Path:
    """Cache one parquet per symbol, skipping files already in the manifest.

    Every symbol is attempted; any failure raises `DownloadError` at the end.
    """
    settings.KLINES_DIR.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest()

    def save_manifest():
        text = json.dumps(manifest, ensure_ascii=False, indent=0, sort_keys=True)
        _write_atomically(_manifest_path(), lambda p: p.write_text(text, encoding="utf-8"))

    failures = {}
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(_update_symbol, s, files, manifest.get(s, {})): s
                for s, files in symbols.items() if files}
        for n, job in enumerate(as_completed(jobs), 1):
            symbol = jobs[job]
            try:
                manifest[symbol] = job.result()
            except Exception as error:  # reported together once every symbol is done
                failures[symbol] = f"{type(error).__name__}: {error}"
                print(f"FAILED {symbol}: {failures[symbol]}", flush=True)
            if n % 25 == 0 or n == len(jobs):
                save_manifest()
                print(f"{n}/{len(jobs)} symbols, {len(failures)} failed", flush=True)
    save_manifest()
    if failures:
        raise DownloadError(failures)
    return settings.KLINES_DIR


def main() -> int:
    started = time.time()
    listed = list_symbols()
    empty = sorted(s for s, files in listed.items() if not files)
    groups: dict[str, list[str]] = {}
    for symbol, files in listed.items():
        if files:
            groups.setdefault(classify(symbol, files[0].month), []).append(symbol)
    eligible = {s: listed[s] for s in sorted(groups.pop("eligible", []))}
    n_files = sum(map(len, eligible.values()))

    print(f"{len(listed)} {settings.QUOTE_ASSET} symbols listed in {time.time() - started:.0f} s")
    print(f"no 1d files up to {settings.DATA_END[:7]} ({len(empty)}): {' '.join(empty)}")
    for reason, names in sorted(groups.items()):
        print(f"excluded {reason} ({len(names)}): {' '.join(sorted(names))}")
    print(f"eligible: {len(eligible)} symbols, {n_files} monthly files", flush=True)

    failures = {}
    try:
        download(eligible)
    except DownloadError as error:
        failures = error.failures
        print(error)
    excluded = ", ".join(f"{reason} {len(names)}" for reason, names in sorted(groups.items()))
    print(f"SUMMARY: {len(eligible)} eligible symbols, {n_files} monthly files, "
          f"{len(failures)} failed symbols; excluded: {excluded}; no 1d files {len(empty)}; "
          f"{time.time() - started:.0f} s")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
