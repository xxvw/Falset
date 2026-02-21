"""ダウ理論ベースの順張りスキャルピング戦略（NautilusTrader）.

アーキテクチャ:
  - 上位足（15分足）でダウ理論によるトレンド判定
  - 下位足（1分足）で押し目・戻りを検出してエントリー
  - 複数ポジション保持可能（HEDGING OMS）
  - 各ポジションにロジックベースの決済・損切
  - 複数ポジション間の相殺（ヘッジ）ロジック
"""

from __future__ import annotations

from dataclasses import dataclass, field

from nautilus_trader.core.message import Event
from nautilus_trader.model.data import Bar, BarType, QuoteTick
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.model.events import PositionChanged, PositionClosed, PositionOpened
from nautilus_trader.model.identifiers import InstrumentId, PositionId
from nautilus_trader.model.objects import Quantity
from nautilus_trader.model.position import Position
from nautilus_trader.trading.strategy import Strategy, StrategyConfig


# ---------------------------------------------------------------------------
# Swing High / Low 検出ユーティリティ
# ---------------------------------------------------------------------------

@dataclass
class SwingPoint:
    price: float
    ts: int  # bar index
    kind: str  # "high" or "low"


def detect_swings(
    highs: list[float],
    lows: list[float],
    lookback: int = 3,
) -> list[SwingPoint]:
    """直近のバーからSwing High / Swing Low を検出する.

    lookback本の前後のバーより高い（低い）場合にSwingとみなす。
    """
    swings: list[SwingPoint] = []
    n = len(highs)
    for i in range(lookback, n - lookback):
        is_high = all(highs[i] > highs[i - j] and highs[i] > highs[i + j] for j in range(1, lookback + 1))
        if is_high:
            swings.append(SwingPoint(highs[i], i, "high"))

        is_low = all(lows[i] < lows[i - j] and lows[i] < lows[i + j] for j in range(1, lookback + 1))
        if is_low:
            swings.append(SwingPoint(lows[i], i, "low"))

    swings.sort(key=lambda s: s.ts)
    return swings


# ---------------------------------------------------------------------------
# ダウ理論トレンド判定
# ---------------------------------------------------------------------------

class DowTrend:
    """ダウ理論によるトレンド状態を管理する.

    上昇トレンド: 高値切り上げ + 安値切り上げ
    下降トレンド: 高値切り下げ + 安値切り下げ
    """

    def __init__(self):
        self.swing_highs: list[float] = []
        self.swing_lows: list[float] = []
        self.trend: int = 0  # 1=上昇, -1=下降, 0=不明

    def update(self, swings: list[SwingPoint]):
        for s in swings:
            if s.kind == "high":
                self.swing_highs.append(s.price)
            else:
                self.swing_lows.append(s.price)

        if len(self.swing_highs) < 2 or len(self.swing_lows) < 2:
            return

        hh = self.swing_highs[-1] > self.swing_highs[-2]  # Higher High
        hl = self.swing_lows[-1] > self.swing_lows[-2]    # Higher Low
        lh = self.swing_highs[-1] < self.swing_highs[-2]  # Lower High
        ll = self.swing_lows[-1] < self.swing_lows[-2]    # Lower Low

        if hh and hl:
            self.trend = 1
        elif lh and ll:
            self.trend = -1

    @property
    def is_uptrend(self) -> bool:
        return self.trend == 1

    @property
    def is_downtrend(self) -> bool:
        return self.trend == -1

    @property
    def last_swing_low(self) -> float | None:
        return self.swing_lows[-1] if self.swing_lows else None

    @property
    def last_swing_high(self) -> float | None:
        return self.swing_highs[-1] if self.swing_highs else None


# ---------------------------------------------------------------------------
# ポジション管理
# ---------------------------------------------------------------------------

@dataclass
class ManagedPosition:
    """ロジックベースで管理するポジション."""
    position_id: PositionId
    side: OrderSide
    entry_price: float
    sl_price: float
    tp_price: float
    entry_reason: str = ""


# ---------------------------------------------------------------------------
# Strategy Config
# ---------------------------------------------------------------------------

class DowScalpConfig(StrategyConfig):
    """ダウ理論スキャルピング戦略の設定.

    短期イントラデイ特化:
      htf = 5分足でトレンド方向を判定
      ltf = 1分足で押し目・戻りをエントリー
    """
    instrument_id: InstrumentId

    # バー設定（Tickから内部集約）
    htf_bar_spec: str = "5-MINUTE-MID-INTERNAL"
    ltf_bar_spec: str = "1-MINUTE-MID-INTERNAL"

    # Swing検出（lookback=2は1分足でも十分反応する）
    htf_swing_lookback: int = 2
    ltf_swing_lookback: int = 2

    # トレード設定
    trade_size: float = 0.1
    max_positions: int = 3
    max_spread: float = 0.50

    # リスク（価格差ベース: XAUUSDは0.01刻み）
    sl_distance: float = 3.00
    tp_distance: float = 5.00

    # 相殺設定
    hedge_max_total_exposure: float = 0.5  # ネットエクスポージャー上限（ロット）
    hedge_loss_threshold: float = -20.0     # この損失を超えたら相殺決済を検討（USD）


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------

class DowScalpStrategy(Strategy):
    """ダウ理論ベースの順張りスキャルピング.

    上位足（15分）:
      - ダウ理論でトレンド方向を判定（HH/HL → 上昇、LH/LL → 下降）

    下位足（1分）:
      - 上昇トレンド時: 安値切り上げの押し目でBUY
      - 下降トレンド時: 高値切り下げの戻りでSELL

    複数ポジション:
      - 最大 max_positions まで同時保有
      - 各ポジションに個別のSL/TP
      - ネットエクスポージャーが上限を超えたら新規エントリー停止
      - 含み損が閾値を超えたポジション同士で相殺決済
    """

    def __init__(self, config: DowScalpConfig):
        super().__init__(config=config)
        self.instrument_id = config.instrument_id

        self.trade_size = Quantity.from_str(str(config.trade_size))
        self.max_positions = config.max_positions
        self.max_spread = config.max_spread
        self.sl_distance = config.sl_distance
        self.tp_distance = config.tp_distance
        self.hedge_max_exposure = config.hedge_max_total_exposure
        self.hedge_loss_threshold = config.hedge_loss_threshold

        # BarType は on_start で構築
        self._htf_bar_type: BarType | None = None
        self._ltf_bar_type: BarType | None = None

        # 上位足ダウ理論
        self._htf_dow = DowTrend()
        self._htf_highs: list[float] = []
        self._htf_lows: list[float] = []

        # 下位足ダウ理論
        self._ltf_dow = DowTrend()
        self._ltf_highs: list[float] = []
        self._ltf_lows: list[float] = []

        # ポジション管理テーブル
        self._managed: dict[PositionId, ManagedPosition] = {}

        # 最新Tick情報
        self._last_bid: float = 0.0
        self._last_ask: float = 0.0

    # ---------------------------------------------------------------
    # Lifecycle
    # ---------------------------------------------------------------

    def on_start(self):
        inst_str = str(self.instrument_id)
        self._htf_bar_type = BarType.from_str(f"{inst_str}-{self.config.htf_bar_spec}")
        self._ltf_bar_type = BarType.from_str(f"{inst_str}-{self.config.ltf_bar_spec}")

        self.subscribe_quote_ticks(self.instrument_id)
        self.subscribe_bars(self._htf_bar_type)
        self.subscribe_bars(self._ltf_bar_type)

    def on_stop(self):
        self.close_all_positions(self.instrument_id)
        self.unsubscribe_quote_ticks(self.instrument_id)
        if self._htf_bar_type:
            self.unsubscribe_bars(self._htf_bar_type)
        if self._ltf_bar_type:
            self.unsubscribe_bars(self._ltf_bar_type)

    # ---------------------------------------------------------------
    # Data handlers
    # ---------------------------------------------------------------

    def on_quote_tick(self, tick: QuoteTick):
        self._last_bid = float(tick.bid_price)
        self._last_ask = float(tick.ask_price)
        self._check_exit_logic()

    def on_bar(self, bar: Bar):
        if bar.bar_type == self._htf_bar_type:
            self._on_htf_bar(bar)
        elif bar.bar_type == self._ltf_bar_type:
            self._on_ltf_bar(bar)

    # ---------------------------------------------------------------
    # 上位足処理（トレンド判定）
    # ---------------------------------------------------------------

    def _on_htf_bar(self, bar: Bar):
        self._htf_highs.append(float(bar.high))
        self._htf_lows.append(float(bar.low))

        lb = self.config.htf_swing_lookback
        if len(self._htf_highs) < lb * 2 + 1:
            return

        swings = detect_swings(
            self._htf_highs, self._htf_lows, lookback=lb,
        )
        self._htf_dow.update(swings)

    # ---------------------------------------------------------------
    # 下位足処理（押し目 / 戻りエントリー）
    # ---------------------------------------------------------------

    def _on_ltf_bar(self, bar: Bar):
        self._ltf_highs.append(float(bar.high))
        self._ltf_lows.append(float(bar.low))

        lb = self.config.ltf_swing_lookback
        if len(self._ltf_highs) < lb * 2 + 1:
            return

        swings = detect_swings(
            self._ltf_highs, self._ltf_lows, lookback=lb,
        )
        self._ltf_dow.update(swings)

        self._check_entry_signal(bar)

    def _check_entry_signal(self, bar: Bar):
        spread = self._last_ask - self._last_bid
        if spread <= 0 or spread > self.max_spread:
            return

        if self._count_open_positions() >= self.max_positions:
            return

        if self._net_exposure_exceeds_limit():
            return

        htf = self._htf_dow
        ltf = self._ltf_dow

        # --- 上昇トレンド + 下位足で押し目（安値切り上げ確認後の反発） ---
        if htf.is_uptrend and ltf.is_uptrend:
            if ltf.last_swing_low is not None:
                close = float(bar.close)
                if close > ltf.last_swing_low:
                    self._enter_long(
                        entry_price=self._last_ask,
                        sl_price=ltf.last_swing_low - self.sl_distance,
                        tp_price=self._last_ask + self.tp_distance,
                        reason="HTF_UP + LTF pullback buy",
                    )

        # --- 下降トレンド + 下位足で戻り（高値切り下げ確認後の反落） ---
        elif htf.is_downtrend and ltf.is_downtrend:
            if ltf.last_swing_high is not None:
                close = float(bar.close)
                if close < ltf.last_swing_high:
                    self._enter_short(
                        entry_price=self._last_bid,
                        sl_price=ltf.last_swing_high + self.sl_distance,
                        tp_price=self._last_bid - self.tp_distance,
                        reason="HTF_DOWN + LTF pullback sell",
                    )

    # ---------------------------------------------------------------
    # エントリー
    # ---------------------------------------------------------------

    def _enter_long(self, entry_price: float, sl_price: float, tp_price: float, reason: str):
        order = self.order_factory.market(
            instrument_id=self.instrument_id,
            order_side=OrderSide.BUY,
            quantity=self.trade_size,
            time_in_force=TimeInForce.IOC,
        )
        self.submit_order(order)
        self._register_pending(order.client_order_id, OrderSide.BUY, entry_price, sl_price, tp_price, reason)

    def _enter_short(self, entry_price: float, sl_price: float, tp_price: float, reason: str):
        order = self.order_factory.market(
            instrument_id=self.instrument_id,
            order_side=OrderSide.SELL,
            quantity=self.trade_size,
            time_in_force=TimeInForce.IOC,
        )
        self.submit_order(order)
        self._register_pending(order.client_order_id, OrderSide.SELL, entry_price, sl_price, tp_price, reason)

    def _register_pending(self, client_order_id, side, entry_price, sl_price, tp_price, reason):
        self._pending_registration = {
            "client_order_id": client_order_id,
            "side": side,
            "entry_price": entry_price,
            "sl_price": sl_price,
            "tp_price": tp_price,
            "reason": reason,
        }

    # ---------------------------------------------------------------
    # イベントハンドラ（ポジション登録）
    # ---------------------------------------------------------------

    def on_event(self, event: Event):
        if isinstance(event, PositionOpened):
            pending = getattr(self, "_pending_registration", None)
            if pending and event.instrument_id == self.instrument_id:
                mp = ManagedPosition(
                    position_id=event.position_id,
                    side=pending["side"],
                    entry_price=pending["entry_price"],
                    sl_price=pending["sl_price"],
                    tp_price=pending["tp_price"],
                    entry_reason=pending["reason"],
                )
                self._managed[event.position_id] = mp
                self._pending_registration = None

        elif isinstance(event, PositionClosed):
            self._managed.pop(event.position_id, None)

    # ---------------------------------------------------------------
    # 決済ロジック（TickごとにSL/TP + 相殺チェック）
    # ---------------------------------------------------------------

    def _check_exit_logic(self):
        if not self._managed:
            return

        positions_to_close: list[Position] = []

        for pos_id, mp in list(self._managed.items()):
            position = self.cache.position(pos_id)
            if position is None or position.is_closed:
                self._managed.pop(pos_id, None)
                continue

            mid = (self._last_bid + self._last_ask) / 2

            # --- ストップロス ---
            if mp.side == OrderSide.BUY and mid <= mp.sl_price:
                positions_to_close.append(position)
            elif mp.side == OrderSide.SELL and mid >= mp.sl_price:
                positions_to_close.append(position)
            # --- テイクプロフィット ---
            elif mp.side == OrderSide.BUY and mid >= mp.tp_price:
                positions_to_close.append(position)
            elif mp.side == OrderSide.SELL and mid <= mp.tp_price:
                positions_to_close.append(position)

        for position in positions_to_close:
            self.close_position(position)

        # --- 相殺ロジック ---
        self._check_hedge_offset()

    def _check_hedge_offset(self):
        """含み損ポジション同士を相殺決済する.

        BUYとSELLの両方が含み損を抱えている場合、
        最も損失の大きいペアを相殺（両方決済）する。
        """
        buys_in_loss: list[tuple[Position, float]] = []
        sells_in_loss: list[tuple[Position, float]] = []

        for pos_id in list(self._managed.keys()):
            position = self.cache.position(pos_id)
            if position is None or position.is_closed:
                continue

            pnl = float(position.unrealized_pnl(self._last_bid if self._managed[pos_id].side == OrderSide.BUY else self._last_ask))

            if pnl < self.hedge_loss_threshold:
                mp = self._managed[pos_id]
                if mp.side == OrderSide.BUY:
                    buys_in_loss.append((position, pnl))
                else:
                    sells_in_loss.append((position, pnl))

        if not buys_in_loss or not sells_in_loss:
            return

        # 最も損失が大きいペアを相殺
        buys_in_loss.sort(key=lambda x: x[1])
        sells_in_loss.sort(key=lambda x: x[1])

        worst_buy = buys_in_loss[0][0]
        worst_sell = sells_in_loss[0][0]

        combined_loss = buys_in_loss[0][1] + sells_in_loss[0][1]
        if combined_loss < self.hedge_loss_threshold:
            self.log.info(
                f"Hedge offset: closing BUY #{worst_buy.id} + SELL #{worst_sell.id} "
                f"(combined loss: {combined_loss:.2f})"
            )
            self.close_position(worst_buy)
            self.close_position(worst_sell)

    # ---------------------------------------------------------------
    # ユーティリティ
    # ---------------------------------------------------------------

    def _count_open_positions(self) -> int:
        return len(self.cache.positions_open(instrument_id=self.instrument_id))

    def _net_exposure_exceeds_limit(self) -> bool:
        """ネットエクスポージャーがリミットを超えているか."""
        positions = self.cache.positions_open(instrument_id=self.instrument_id)
        net = 0.0
        for pos in positions:
            qty = float(pos.quantity)
            if pos.side.name == "LONG":
                net += qty
            else:
                net -= qty
        return abs(net) >= self.hedge_max_exposure
