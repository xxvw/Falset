"""MT5ライブ取引モジュール.

バックテストで検証されたエッジをMT5でライブ実行する。
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import MetaTrader5 as mt5
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("mt5_trader.log"),
    ],
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


class MT5Trader:
    """MT5ライブ取引クラス."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.symbol = cfg["instrument"]["symbol"]
        self.live_cfg = cfg["live"]
        self.magic = self.live_cfg["magic_number"]
        self.default_lot = self.live_cfg["default_lot_size"]
        self.max_lot = self.live_cfg["max_lot_size"]
        self.max_spread = self.live_cfg["max_spread_points"]
        self.sl_points = self.live_cfg["stop_loss_points"]
        self.tp_points = self.live_cfg["take_profit_points"]
        self._connected = False

    def connect(self) -> bool:
        if not mt5.initialize():
            logger.error(f"MT5 initialize failed: {mt5.last_error()}")
            return False

        mt5_cfg = self.cfg["mt5"]
        if mt5_cfg["login"] and mt5_cfg["password"] and mt5_cfg["server"]:
            if not mt5.login(
                mt5_cfg["login"],
                password=mt5_cfg["password"],
                server=mt5_cfg["server"],
            ):
                logger.error(f"MT5 login failed: {mt5.last_error()}")
                mt5.shutdown()
                return False

        info = mt5.terminal_info()
        logger.info(f"Connected to MT5: {info.company}")
        self._connected = True
        return True

    def disconnect(self):
        mt5.shutdown()
        self._connected = False
        logger.info("Disconnected from MT5")

    def get_tick(self) -> mt5.Tick | None:
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            logger.warning(f"Cannot get tick for {self.symbol}")
        return tick

    def get_spread(self) -> float | None:
        tick = self.get_tick()
        if tick is None:
            return None
        return tick.ask - tick.bid

    def check_spread(self) -> bool:
        """スプレッドが許容範囲内か確認."""
        info = mt5.symbol_info(self.symbol)
        if info is None:
            return False
        spread = info.spread
        if spread > self.max_spread:
            logger.debug(f"Spread too wide: {spread} > {self.max_spread}")
            return False
        return True

    def get_positions(self) -> list:
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return []
        return [p for p in positions if p.magic == self.magic]

    def open_position(
        self,
        side: str,
        lot: float | None = None,
    ) -> mt5.OrderSendResult | None:
        """ポジションを開く. side: 'buy' or 'sell'."""
        if not self.check_spread():
            logger.warning("Spread too wide, skipping order")
            return None

        lot = lot or self.default_lot
        if lot > self.max_lot:
            lot = self.max_lot
            logger.warning(f"Lot capped at max: {self.max_lot}")

        tick = self.get_tick()
        if tick is None:
            return None

        if side == "buy":
            order_type = mt5.ORDER_TYPE_BUY
            price = tick.ask
            sl = price - self.sl_points * mt5.symbol_info(self.symbol).point
            tp = price + self.tp_points * mt5.symbol_info(self.symbol).point
        elif side == "sell":
            order_type = mt5.ORDER_TYPE_SELL
            price = tick.bid
            sl = price + self.sl_points * mt5.symbol_info(self.symbol).point
            tp = price - self.tp_points * mt5.symbol_info(self.symbol).point
        else:
            logger.error(f"Invalid side: {side}")
            return None

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": lot,
            "type": order_type,
            "price": price,
            "sl": round(sl, 2),
            "tp": round(tp, 2),
            "deviation": 20,
            "magic": self.magic,
            "comment": "tickea-1",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result is None:
            logger.error(f"order_send returned None: {mt5.last_error()}")
            return None

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(
                f"Order failed: retcode={result.retcode}, "
                f"comment={result.comment}"
            )
            return None

        logger.info(
            f"Opened {side.upper()} {lot} lots at {price:.2f}, "
            f"SL={sl:.2f}, TP={tp:.2f}, ticket={result.order}"
        )
        return result

    def close_position(self, position) -> mt5.OrderSendResult | None:
        """ポジションを決済する."""
        tick = self.get_tick()
        if tick is None:
            return None

        if position.type == mt5.ORDER_TYPE_BUY:
            order_type = mt5.ORDER_TYPE_SELL
            price = tick.bid
        else:
            order_type = mt5.ORDER_TYPE_BUY
            price = tick.ask

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": position.volume,
            "type": order_type,
            "position": position.ticket,
            "price": price,
            "deviation": 20,
            "magic": self.magic,
            "comment": "tickea-1 close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result is None:
            logger.error(f"Close order_send returned None: {mt5.last_error()}")
            return None

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(
                f"Close failed: retcode={result.retcode}, "
                f"comment={result.comment}"
            )
            return None

        logger.info(
            f"Closed position ticket={position.ticket} at {price:.2f}, "
            f"profit={position.profit:.2f}"
        )
        return result

    def close_all(self):
        """全ポジションを決済."""
        positions = self.get_positions()
        for pos in positions:
            self.close_position(pos)
        if positions:
            logger.info(f"Closed {len(positions)} positions")


def main():
    parser = argparse.ArgumentParser(description="MT5 XAUUSD Live Trader")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--action",
        choices=["buy", "sell", "close_all", "status"],
        required=True,
    )
    parser.add_argument("--lot", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    trader = MT5Trader(cfg)

    if not trader.connect():
        return

    try:
        if args.action == "buy":
            trader.open_position("buy", lot=args.lot)
        elif args.action == "sell":
            trader.open_position("sell", lot=args.lot)
        elif args.action == "close_all":
            trader.close_all()
        elif args.action == "status":
            positions = trader.get_positions()
            spread = trader.get_spread()
            tick = trader.get_tick()
            print(f"Symbol: {trader.symbol}")
            if tick:
                print(f"Bid: {tick.bid:.2f}, Ask: {tick.ask:.2f}")
            if spread is not None:
                print(f"Spread: {spread:.2f}")
            print(f"Open positions: {len(positions)}")
            for p in positions:
                side = "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL"
                print(
                    f"  #{p.ticket} {side} {p.volume} lots "
                    f"@ {p.price_open:.2f}, P&L={p.profit:.2f}"
                )
    finally:
        trader.disconnect()


if __name__ == "__main__":
    main()
