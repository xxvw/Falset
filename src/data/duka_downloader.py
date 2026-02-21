"""DukascopyからXAUUSDのTickデータをダウンロードする.

Dukascopyのデータフィード（datafeed.dukascopy.com）に直接アクセスし、
bi5（LZMA圧縮バイナリ）形式のTickデータをCSVに変換して保存する。

外部ライブラリ不要（標準ライブラリ + pandas のみ）。
"""

from __future__ import annotations

import argparse
import struct
import time
from datetime import datetime, timedelta, timezone
from lzma import FORMAT_AUTO, LZMADecompressor, LZMAError
from pathlib import Path
from urllib import request
from urllib.error import HTTPError

import pandas as pd
import yaml

DUKASCOPY_URL = "https://datafeed.dukascopy.com/datafeed"

# XAUUSD は価格を1000で割る（JPY系も同じ）
POINT_DIVISORS = {
    "XAUUSD": 1000,
    "XAGUSD": 1000,
    "USDRUB": 1000,
}
DEFAULT_POINT = 100000


def decompress_lzma(data: bytes) -> bytes:
    """Dukascopy bi5ファイルをLZMA解凍する."""
    results = []
    while True:
        decomp = LZMADecompressor(FORMAT_AUTO, None, None)
        try:
            res = decomp.decompress(data)
        except LZMAError:
            if results:
                break
            else:
                raise
        results.append(res)
        data = decomp.unused_data
        if not data:
            break
        if not decomp.eof:
            raise LZMAError("Compressed data ended before end-of-stream marker")
    return b"".join(results)


def tokenize(buffer: bytes) -> list[tuple]:
    """バイナリバッファを20バイト単位のトークンに分割する.

    フォーマット: >3I2f (big-endian, 3×uint32 + 2×float32)
    フィールド: time_ms, ask_raw, bid_raw, ask_vol, bid_vol
    """
    token_size = 20
    count = len(buffer) // token_size
    return [
        struct.unpack_from(">3I2f", buffer, token_size * i)
        for i in range(count)
    ]


def normalize_tick(
    symbol: str,
    day: datetime,
    time_ms: int,
    ask_raw: int,
    bid_raw: int,
    ask_vol: float,
    bid_vol: float,
) -> list:
    """生のTick値を実際の価格に変換する."""
    ts = day + timedelta(milliseconds=time_ms)
    point = POINT_DIVISORS.get(symbol.upper(), DEFAULT_POINT)
    return [
        ts,
        round(ask_raw / point, 5),
        round(bid_raw / point, 5),
        round(ask_vol * 1_000_000),
        round(bid_vol * 1_000_000),
    ]


def download_hour(symbol: str, day: datetime, hour: int, retries: int = 3) -> list:
    """1時間分のTickデータをDukascopyからDLする."""
    # DukascopyのURLは月が0始まり（1月 → 00）
    url = (
        f"{DUKASCOPY_URL}/{symbol}/"
        f"{day.year:04d}/{day.month - 1:02d}/{day.day:02d}/"
        f"{hour:02d}h_ticks.bi5"
    )

    for attempt in range(retries):
        try:
            req = request.Request(
                url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/120.0.0.0 Safari/537.36"
                    )
                },
            )
            with request.urlopen(req, timeout=60) as res:
                body = res.read()
            break
        except HTTPError as e:
            if e.code == 404:
                return []
            print(f"  HTTP {e.code} for {url} (attempt {attempt + 1}/{retries})")
            if attempt < retries - 1:
                time.sleep(3)
        except Exception as e:
            print(f"  Error: {e} (attempt {attempt + 1}/{retries})")
            if attempt < retries - 1:
                time.sleep(3)
    else:
        return []

    if not body:
        return []

    try:
        data = decompress_lzma(body)
    except LZMAError as e:
        print(f"  LZMA error for {url}: {e}")
        return []

    tokens = tokenize(data)
    day_hour = day.replace(hour=hour, minute=0, second=0, microsecond=0)
    return [normalize_tick(symbol, day_hour, *t) for t in tokens]


def download_day(symbol: str, day: datetime, workers: int = 4) -> list:
    """1日分（0〜23時）のTickデータを並列DLする."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    all_ticks: list = [None] * 24

    def fetch(hour):
        return hour, download_hour(symbol, day, hour)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(fetch, h): h for h in range(24)}
        for fut in as_completed(futures):
            hour, ticks = fut.result()
            all_ticks[hour] = ticks

    return [t for bucket in all_ticks if bucket for t in bucket]


def download_range(
    symbol: str,
    start: datetime,
    end: datetime,
    output_dir: Path,
    chunk_days: int = 30,
) -> list[Path]:
    """期間全体のTickデータをチャンク単位でCSVに保存する."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_files = []

    current = start
    while current <= end:
        chunk_end = min(current + timedelta(days=chunk_days - 1), end)
        chunk_ticks = []

        d = current
        while d <= chunk_end:
            print(f"  Downloading {symbol} {d.strftime('%Y-%m-%d')}...")
            ticks = download_day(symbol, d)
            chunk_ticks.extend(ticks)
            d += timedelta(days=1)
            time.sleep(0.5)  # レートリミット回避

        if chunk_ticks:
            df = pd.DataFrame(
                chunk_ticks,
                columns=["timestamp", "ask_price", "bid_price", "ask_volume", "bid_volume"],
            )
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.sort_values("timestamp").reset_index(drop=True)

            fname = (
                f"{symbol}_duka_"
                f"{current.strftime('%Y%m%d')}_"
                f"{chunk_end.strftime('%Y%m%d')}.csv"
            )
            fpath = output_dir / fname
            df.to_csv(fpath, index=False)
            print(f"  Saved {len(df):,} ticks -> {fpath.name}")
            saved_files.append(fpath)
        else:
            print(f"  No data for {current.date()} - {chunk_end.date()}")

        current = chunk_end + timedelta(days=1)

    return saved_files


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Download XAUUSD tick data from Dukascopy (no external library needed)"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--start", default=None, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="End date YYYY-MM-DD")
    parser.add_argument(
        "--chunk-days",
        type=int,
        default=30,
        help="Days per CSV chunk (default: 30)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    symbol = cfg["instrument"]["symbol"]
    raw_dir = Path(cfg["data"]["raw_dir"])

    start_str = args.start or cfg["periods"]["edge_discovery"]["start"]
    end_str = args.end or cfg["periods"]["backtest"]["end"]

    start = datetime.strptime(start_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end = datetime.strptime(end_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    print(f"Downloading {symbol} tick data from Dukascopy")
    print(f"Period : {start.date()} -> {end.date()}")
    print(f"Output : {raw_dir}/")
    print()

    files = download_range(symbol, start, end, raw_dir, chunk_days=args.chunk_days)

    print()
    print(f"Done. {len(files)} file(s) saved to {raw_dir}/")


if __name__ == "__main__":
    main()
