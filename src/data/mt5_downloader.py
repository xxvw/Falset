"""MT5からXAUUSDのTickデータを取得してParquet形式で保存する."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import MetaTrader5 as mt5
import pandas as pd
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def connect_mt5(cfg: dict) -> bool:
    if not mt5.initialize():
        print(f"MT5 initialize failed: {mt5.last_error()}")
        return False

    login = cfg["mt5"]["login"]
    password = cfg["mt5"]["password"]
    server = cfg["mt5"]["server"]

    if login and password and server:
        authorized = mt5.login(login, password=password, server=server)
        if not authorized:
            print(f"MT5 login failed: {mt5.last_error()}")
            mt5.shutdown()
            return False

    return True


def download_ticks(
    symbol: str,
    start: datetime,
    end: datetime,
    output_dir: Path,
) -> Path | None:
    """MT5からTick履歴をダウンロードしてParquetで保存する."""
    ticks = mt5.copy_ticks_range(symbol, start, end, mt5.COPY_TICKS_ALL)
    if ticks is None or len(ticks) == 0:
        print(f"No ticks received for {symbol}: {mt5.last_error()}")
        return None

    df = pd.DataFrame(ticks)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.rename(columns={
        "time": "timestamp",
        "bid": "bid_price",
        "ask": "ask_price",
        "volume_real": "volume",
    })
    df = df[["timestamp", "bid_price", "ask_price", "volume"]]
    df = df.set_index("timestamp").sort_index()

    output_dir.mkdir(parents=True, exist_ok=True)
    start_str = start.strftime("%Y%m%d")
    end_str = end.strftime("%Y%m%d")
    filename = f"{symbol}_mt5_{start_str}_{end_str}.parquet"
    output_path = output_dir / filename
    df.to_parquet(output_path, engine="pyarrow")
    print(f"Saved {len(df):,} ticks to {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Download XAUUSD tick data from MT5")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--start", default="2025-01-05", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2026-02-18", help="End date (YYYY-MM-DD)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    symbol = cfg["instrument"]["symbol"]
    raw_dir = Path(cfg["data"]["raw_dir"])

    start = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end = datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    if not connect_mt5(cfg):
        sys.exit(1)

    try:
        # 月単位でチャンク分割（大量データ対策）
        current = start
        while current < end:
            next_month = (current.month % 12) + 1
            next_year = current.year + (1 if next_month == 1 else 0)
            chunk_end = min(
                datetime(next_year, next_month, 1, tzinfo=timezone.utc),
                end,
            )
            print(f"Downloading {symbol}: {current.date()} -> {chunk_end.date()}")
            download_ticks(symbol, current, chunk_end, raw_dir)
            current = chunk_end
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    main()
