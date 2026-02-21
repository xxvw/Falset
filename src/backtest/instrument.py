"""XAUUSDインストゥルメント定義（NautilusTrader用）."""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.model.currencies import USD
from nautilus_trader.model.currency import Currency
from nautilus_trader.model.identifiers import InstrumentId, Symbol
from nautilus_trader.model.instruments import CurrencyPair
from nautilus_trader.model.objects import Money, Price, Quantity


XAU = Currency(
    code="XAU",
    precision=2,
    iso4217=959,
    name="Gold",
    currency_type=2,  # COMMODITY
)


def create_xauusd(venue_name: str = "SIM") -> CurrencyPair:
    """XAUUSD CurrencyPairインストゥルメントを生成する."""
    return CurrencyPair(
        instrument_id=InstrumentId(Symbol("XAUUSD"), venue=InstrumentId.from_str(f"XAUUSD.{venue_name}").venue),
        raw_symbol=Symbol("XAUUSD"),
        base_currency=XAU,
        quote_currency=USD,
        price_precision=2,
        size_precision=2,
        price_increment=Price.from_str("0.01"),
        size_increment=Quantity.from_str("0.01"),
        lot_size=Quantity.from_str("1"),
        max_quantity=Quantity.from_str("1000"),
        min_quantity=Quantity.from_str("0.01"),
        max_price=Price.from_str("99999.99"),
        min_price=Price.from_str("0.01"),
        margin_init=Decimal("0.05"),
        margin_maint=Decimal("0.03"),
        maker_fee=Decimal("0"),
        taker_fee=Decimal("0"),
        ts_event=0,
        ts_init=0,
    )


XAUUSD_SIM = create_xauusd("SIM")
