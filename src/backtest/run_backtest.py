"""NautilusTrader BacktestNodeによるXAUUSDバックテスト実行スクリプト.

スプレッド込みのTickレベルバックテストを実行する。
"""

from __future__ import annotations

import argparse
from decimal import Decimal
from pathlib import Path

import yaml

from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.backtest.node import (
    BacktestDataConfig,
    BacktestEngineConfig,
    BacktestNode,
    BacktestRunConfig,
    BacktestVenueConfig,
)
from nautilus_trader.config import ImportableStrategyConfig, LoggingConfig
from nautilus_trader.config import ImportableFillModelConfig
from nautilus_trader.model import QuoteTick, Venue
from nautilus_trader.persistence.catalog import ParquetDataCatalog


EDGE_DISCOVERY_START = "2026-02-17T00:00:00Z"
EDGE_DISCOVERY_END   = "2026-02-18T23:59:59Z"

BACKTEST_START = "2026-02-19T00:00:00Z"
BACKTEST_END   = "2026-02-19T23:59:59Z"


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_venue_config(cfg: dict) -> BacktestVenueConfig:
    bt = cfg["backtest"]
    fm = bt["fill_model"]
    return BacktestVenueConfig(
        name=bt["venue_name"],
        oms_type=bt["oms_type"],
        account_type=bt["account_type"],
        base_currency=bt["base_currency"],
        starting_balances=[bt["starting_balance"]],
        fill_model=ImportableFillModelConfig(
            fill_model_path="nautilus_trader.backtest.models:FillModel",
            config_path="nautilus_trader.backtest.config:FillModelConfig",
            config={
                "prob_fill_on_limit": fm["prob_fill_on_limit"],
                "prob_fill_on_stop": fm["prob_fill_on_stop"],
                "prob_slippage": fm["prob_slippage"],
                "random_seed": fm["random_seed"],
            },
        ),
    )


def run_backtest(
    catalog_path: str,
    venue_config: BacktestVenueConfig,
    instrument_id: str,
    start_time: str,
    end_time: str,
    strategy_config: dict | None = None,
):
    """バックテストを実行して結果を返す."""
    if strategy_config is None:
        strategy_config = {
            "instrument_id": instrument_id,
            "htf_bar_spec": "5-MINUTE-MID-INTERNAL",
            "ltf_bar_spec": "1-MINUTE-MID-INTERNAL",
            "htf_swing_lookback": 2,
            "ltf_swing_lookback": 2,
            "trade_size": 0.1,
            "max_positions": 3,
            "max_spread": 0.50,
            "sl_distance": 3.00,
            "tp_distance": 5.00,
            "hedge_max_total_exposure": 0.5,
            "hedge_loss_threshold": -20.0,
        }

    data_config = BacktestDataConfig(
        catalog_path=catalog_path,
        data_cls=QuoteTick,
        instrument_id=instrument_id,
        start_time=start_time,
        end_time=end_time,
    )

    engine_config = BacktestEngineConfig(
        strategies=[
            ImportableStrategyConfig(
                strategy_path="src.strategy.base_strategy:DowScalpStrategy",
                config_path="src.strategy.base_strategy:DowScalpConfig",
                config=strategy_config,
            ),
        ],
        logging=LoggingConfig(log_level="INFO"),
    )

    config = BacktestRunConfig(
        engine=engine_config,
        venues=[venue_config],
        data=[data_config],
    )

    node = BacktestNode(configs=[config])
    results = node.run()

    engine: BacktestEngine = node.get_engine(config.id)
    venue_name = venue_config.name

    print("\n" + "=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
    print(f"Period: {start_time} -> {end_time}")
    print()

    orders_report = engine.trader.generate_order_fills_report()
    positions_report = engine.trader.generate_positions_report()
    account_report = engine.trader.generate_account_report(Venue(venue_name))

    print(f"Total Orders: {len(orders_report)}")
    print(f"Total Positions: {len(positions_report)}")

    if len(positions_report) > 0:
        positions_report["pnl_numeric"] = positions_report["realized_pnl"].apply(
            lambda x: float(str(x).replace(f" {venue_config.base_currency}", "").replace(",", ""))
            if isinstance(x, str) else float(x)
        )

        winning = positions_report[positions_report["pnl_numeric"] > 0]
        losing = positions_report[positions_report["pnl_numeric"] < 0]
        win_rate = len(winning) / len(positions_report) * 100

        total_pnl = positions_report["pnl_numeric"].sum()
        avg_pnl = positions_report["pnl_numeric"].mean()

        print(f"\nWin Rate: {win_rate:.1f}%")
        print(f"Total P&L: {total_pnl:.2f} USD")
        print(f"Average P&L: {avg_pnl:.2f} USD")
        print(f"Best Trade: {positions_report['pnl_numeric'].max():.2f} USD")
        print(f"Worst Trade: {positions_report['pnl_numeric'].min():.2f} USD")

        if len(winning) > 0 and len(losing) > 0:
            avg_win = winning["pnl_numeric"].mean()
            avg_loss = abs(losing["pnl_numeric"].mean())
            profit_factor = winning["pnl_numeric"].sum() / abs(losing["pnl_numeric"].sum())
            print(f"\nProfit Factor: {profit_factor:.2f}")
            print(f"Avg Win: {avg_win:.2f} USD")
            print(f"Avg Loss: {avg_loss:.2f} USD")

    print("\n--- Account ---")
    print(account_report.tail(3).to_string())
    print("=" * 60)

    return results, engine


def main():
    parser = argparse.ArgumentParser(description="Run XAUUSD backtest with NautilusTrader")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--mode",
        choices=["edge_discovery", "backtest", "both"],
        default="backtest",
        help="Which period to run",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    catalog_path = str(Path(cfg["data"]["catalog_dir"]).resolve())
    venue_config = create_venue_config(cfg)

    catalog = ParquetDataCatalog(catalog_path)
    instruments = catalog.instruments()
    if not instruments:
        print("No instruments in catalog. Run catalog_builder.py first.")
        return

    instrument_id = str(instruments[0].id)
    print(f"Instrument: {instrument_id}")

    if args.mode in ("edge_discovery", "both"):
        print("\n>>> Running Edge Discovery period <<<")
        run_backtest(
            catalog_path=catalog_path,
            venue_config=venue_config,
            instrument_id=instrument_id,
            start_time=EDGE_DISCOVERY_START,
            end_time=EDGE_DISCOVERY_END,
        )

    if args.mode in ("backtest", "both"):
        print("\n>>> Running Backtest (out-of-sample) period <<<")
        run_backtest(
            catalog_path=catalog_path,
            venue_config=venue_config,
            instrument_id=instrument_id,
            start_time=BACKTEST_START,
            end_time=BACKTEST_END,
        )


if __name__ == "__main__":
    main()
