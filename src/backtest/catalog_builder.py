"""DukascopyのTickデータCSVをNautilusTrader ParquetDataCatalogに変換する."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
import yaml

from nautilus_trader.persistence.catalog import ParquetDataCatalog
from nautilus_trader.persistence.wranglers import QuoteTickDataWrangler

from src.backtest.instrument import create_xauusd


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_dukascopy_csv(file_path: Path) -> pd.DataFrame:
    """Dukascopy形式のCSVを読み込んでNautilus互換DataFrameに変換する.

    Dukascopy Tick CSVは通常以下の形式:
      timestamp, bid, ask, bid_volume, ask_volume
    """
    try:
        df = pd.read_csv(
            file_path,
            header=0,
            parse_dates=[0],
        )
    except Exception:
        df = pd.read_csv(
            file_path,
            header=None,
            names=["timestamp", "bid_price", "ask_price", "bid_volume", "ask_volume"],
            parse_dates=[0],
        )

    col_map = {}
    columns_lower = [c.lower().strip() for c in df.columns]
    for i, col_name in enumerate(columns_lower):
        orig = df.columns[i]
        if "time" in col_name or "date" in col_name:
            col_map[orig] = "timestamp"
        elif "bid" in col_name and ("price" in col_name or col_name == "bid"):
            col_map[orig] = "bid_price"
        elif "ask" in col_name and ("price" in col_name or col_name == "ask"):
            col_map[orig] = "ask_price"

    if col_map:
        df = df.rename(columns=col_map)

    if "timestamp" not in df.columns:
        df = df.rename(columns={df.columns[0]: "timestamp"})

    if "bid_price" not in df.columns:
        for col in df.columns:
            if col != "timestamp" and "bid" in col.lower():
                df = df.rename(columns={col: "bid_price"})
                break
        else:
            df = df.rename(columns={df.columns[1]: "bid_price"})

    if "ask_price" not in df.columns:
        for col in df.columns:
            if col != "timestamp" and "ask" in col.lower():
                df = df.rename(columns={col: "ask_price"})
                break
        else:
            df = df.rename(columns={df.columns[2]: "ask_price"})

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.set_index("timestamp")
    df = df[["bid_price", "ask_price"]].sort_index()
    df["bid_price"] = pd.to_numeric(df["bid_price"], errors="coerce")
    df["ask_price"] = pd.to_numeric(df["ask_price"], errors="coerce")
    df = df.dropna()

    return df


def load_mt5_parquet(file_path: Path) -> pd.DataFrame:
    """MT5ダウンローダーが出力したParquetを読み込む."""
    df = pd.read_parquet(file_path, engine="pyarrow")
    if "bid_price" in df.columns and "ask_price" in df.columns:
        return df[["bid_price", "ask_price"]].sort_index()
    raise ValueError(f"Unexpected columns in {file_path}: {df.columns.tolist()}")


def build_catalog(
    raw_dir: Path,
    catalog_dir: Path,
    venue_name: str = "SIM",
    clean: bool = False,
) -> ParquetDataCatalog:
    """生データファイルからParquetDataCatalogを構築する."""
    instrument = create_xauusd(venue_name)
    wrangler = QuoteTickDataWrangler(instrument)

    if clean and catalog_dir.exists():
        shutil.rmtree(catalog_dir)
    catalog_dir.mkdir(parents=True, exist_ok=True)
    catalog = ParquetDataCatalog(str(catalog_dir))

    catalog.write_data([instrument])
    print(f"Instrument written: {instrument.id}")

    all_dfs = []
    files = sorted(raw_dir.glob("*"))
    for file_path in files:
        if file_path.suffix == ".csv" or file_path.name.endswith(".csv.gz"):
            print(f"Loading CSV: {file_path.name}")
            df = load_dukascopy_csv(file_path)
            all_dfs.append(df)
        elif file_path.suffix == ".parquet":
            print(f"Loading Parquet: {file_path.name}")
            df = load_mt5_parquet(file_path)
            all_dfs.append(df)

    if not all_dfs:
        print(f"No data files found in {raw_dir}")
        print("Dukascopy CSV または MT5 Parquet ファイルを配置してください")
        return catalog

    combined = pd.concat(all_dfs).sort_index()
    combined = combined[~combined.index.duplicated(keep="first")]
    print(f"Total ticks: {len(combined):,}")

    ticks = wrangler.process(combined)
    catalog.write_data(ticks)
    print(f"Ticks written to catalog: {len(ticks):,}")

    return catalog


def main():
    parser = argparse.ArgumentParser(description="Build NautilusTrader data catalog")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--clean", action="store_true", help="Wipe existing catalog")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = Path(cfg["data"]["raw_dir"])
    catalog_dir = Path(cfg["data"]["catalog_dir"])
    venue_name = cfg["backtest"]["venue_name"]

    build_catalog(raw_dir, catalog_dir, venue_name, clean=args.clean)
    print("Catalog build complete.")


if __name__ == "__main__":
    main()
