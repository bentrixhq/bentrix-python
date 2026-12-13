"""**The workbench's records and enumerated words** - generated from the Bench table (``benchapi.rs``).

Holds no I/O and names no client: the blocking ``Bench`` (``bentrix.core``) imports it, and so will any other that reads the
engine's answers. Each kind's fields are the engine's own answer, field for field: ``sdk/python/tests/test_bench.py``'s
census reads them off a workbench and refuses one declared and not answered, or answered and not declared. A record is a ``dict`` whose keys read as attributes too (``position.sl`` and ``position["sl"]``); each
kind declares its fields, so an editor completes them and a typo fails at the attribute, naming the fields there are. An
enumerated word is a ``Literal``. A record's reader is a plain function of a value (``read_position``).

Regenerate: ``BX_WRITE_SDK=1`` on bentrix-shell's test ``the_python_records_are_the_tables``.
"""

from typing import Any, Dict, List, Literal, Mapping, Optional

# ---- the enumerated words a record carries ----------------------------------------------------------

#: Which way a position or a deal went.
Side = Literal["buy", "sell"]

#: A resting order's kind.
OrderKind = Literal["buy_limit", "sell_limit", "buy_stop", "sell_stop", "buy_stop_limit", "sell_stop_limit"]

#: Whether a deal opened, closed, reversed or closed-by a position.
DealEntry = Literal["in", "out", "in_out", "out_by"]

#: Why a deal was made: an order made it, the venue's own stop or target or stop-out, or the venue by itself.
DealReason = Literal["order", "sl", "tp", "stop_out", "venue"]

#: What an order came to: the venue's word (on a real account sent or awaiting_person).
Outcome = Literal["accepted", "filled", "placed", "modified", "closed", "cancelled", "refused", "sent", "awaiting_person"]


class _Record(dict):
    """**A record of the workbench's**: a dict whose keys read as attributes too (``position.sl`` and
    ``position["sl"]``). Each kind declares its fields - an editor completes them, and a typo fails at the attribute, naming
    the fields there are."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            fields = ", ".join(_fields(type(self)) or sorted(self))
            raise AttributeError(f"{type(self).__name__} has no {name!r}; it has {fields}") from None

    def __dir__(self) -> List[str]:
        return sorted(set(super().__dir__()) | set(_fields(type(self))) | set(self))


def _fields(kind: type) -> List[str]:
    """A record kind's declared fields, in order, from its annotations."""
    out: List[str] = []
    for k in reversed(kind.__mro__):
        out += [f for f in k.__dict__.get("__annotations__", {}) if f not in out]
    return out


class Position(_Record):
    """An open position, as the workbench's book holds it."""

    #: Its ticket.
    ticket: int
    #: Its market.
    symbol: str
    #: Which way it went.
    side: Side
    #: Its volume, in lots.
    volume: float
    #: The price it opened at.
    price_open: float
    #: The price it stands at.
    price_current: float
    #: Its stop, 0 for none.
    sl: float
    #: Its target, 0 for none.
    tp: float
    #: What it holds, in the account's currency.
    profit: float
    #: The opening side's charge, money out negative as a deal's and the account's.
    commission: float
    #: The swap it has taken.
    swap: float
    #: When it opened.
    opened_ms: int
    #: Its identifier.
    identifier: int
    #: Its group's magic number.
    magic: int
    #: Its label.
    tag: Optional[str]
    #: Its group.
    group: Optional[int]
    #: Its trailing distance, in points.
    trail: Optional[float]
    #: The best it has been, in money.
    best: Optional[float]
    #: The worst it has been, in money.
    worst: Optional[float]
    #: The best price it saw.
    best_price: Optional[float]
    #: The worst price it saw.
    worst_price: Optional[float]

    @property
    def lots(self) -> float:
        """Its volume, in lots."""
        return self["volume"]

    @property
    def entry(self) -> float:
        """The price it opened at."""
        return self["price_open"]


class Order(_Record):
    """A resting order, as the workbench's book holds it."""

    #: Its ticket.
    ticket: int
    #: Its market.
    symbol: str
    #: Its kind.
    kind: OrderKind
    #: Its volume, in lots.
    volume: float
    #: Its price.
    price: float
    #: The limit price of a stop-limit order.
    stop_limit: Optional[float]
    #: Its stop, 0 for none.
    sl: float
    #: Its target, 0 for none.
    tp: float
    #: When it expires.
    expires_ms: Optional[int]
    #: Its group's magic number.
    magic: int
    #: Its label.
    tag: Optional[str]
    #: Its group.
    group: Optional[int]

    @property
    def lots(self) -> float:
        """Its volume, in lots."""
        return self["volume"]


class Account(_Record):
    """The workbench's account, in its currency: what it holds now and its totals since the workbench began."""

    #: The workbench's address.
    bench: str
    #: Where its prices come from.
    source: str
    #: The account's currency.
    currency: str
    #: The balance.
    balance: float
    #: The equity.
    equity: float
    #: The margin held.
    margin: float
    #: The free margin.
    free_margin: float
    #: The margin level, in per cent.
    margin_level_pct: Optional[float]
    #: The margin level at which positions are closed, in per cent.
    stop_out_pct: Optional[float]
    #: The leverage.
    leverage: Optional[int]
    #: The open positions' profit.
    profit: Optional[float]
    #: What closed deals made since the workbench began.
    realized: Optional[float]
    #: The commission paid since the workbench began.
    commission: Optional[float]
    #: The swap paid since the workbench began.
    swap: Optional[float]
    #: The highest equity since the workbench began.
    peak_equity: Optional[float]
    #: How far the equity stands under its peak.
    drawdown: Optional[float]
    #: The deepest drawdown since the workbench began.
    max_drawdown: Optional[float]

    @property
    def free(self) -> float:
        """The free margin."""
        return self["free_margin"]

    @property
    def level(self) -> Optional[float]:
        """The margin level, in per cent."""
        return self["margin_level_pct"]

    @property
    def peak(self) -> Optional[float]:
        """The highest equity since the workbench began."""
        return self["peak_equity"]


class Deal(_Record):
    """A deal: an entry in, out, in_out or out_by, at time_ms and price, and what it made."""

    #: Its ticket.
    ticket: int
    #: The order that made it.
    order: int
    #: The position it belongs to.
    position: int
    #: Its market.
    symbol: str
    #: Which way it went.
    side: Side
    #: Whether it opened or closed.
    entry: DealEntry
    #: Its volume, in lots.
    volume: float
    #: Its price.
    price: float
    #: When it was made.
    time_ms: int
    #: What it made.
    profit: float
    #: Its commission.
    commission: float
    #: Its swap.
    swap: float
    #: Its group's magic number.
    magic: int
    #: Its label.
    tag: Optional[str]
    #: Its group.
    group: Optional[int]
    #: The best the position was, in money.
    best: Optional[float]
    #: The worst the position was, in money.
    worst: Optional[float]
    #: The best price the position saw.
    best_price: Optional[float]
    #: The worst price the position saw.
    worst_price: Optional[float]
    #: Why it was made; none on a real account's.
    reason: Optional[DealReason]

    @property
    def lots(self) -> float:
        """Its volume, in lots."""
        return self["volume"]


class Event(_Record):
    """One entry of the venue's event log: its type and reason, at time_ms, numbered by seq."""

    #: Its number in the log.
    seq: int
    #: What happened.
    type: str
    #: Why.
    reason: Optional[str]
    #: When.
    time_ms: int
    #: The market, when one.
    symbol: Optional[str]
    #: The side, when one.
    side: Optional[str]
    #: The volume, when one.
    volume: Optional[float]
    #: The price, when one.
    price: Optional[float]
    #: The bid, when one.
    bid: Optional[float]
    #: The ask, when one.
    ask: Optional[float]
    #: An amount of money, when one.
    amount: Optional[float]
    #: The order, when one.
    order: Optional[int]
    #: The position, when one.
    position: Optional[int]
    #: What set it off, when one.
    trigger: Optional[str]
    #: Its label.
    tag: Optional[str]
    #: Its group.
    group: Optional[int]


class Quote(_Record):
    """A market's bid and ask at the clock, at_ms the tick's moment (none before the first)."""

    #: The market.
    symbol: str
    #: The bid.
    bid: float
    #: The ask.
    ask: float
    #: The decimals of its prices.
    digits: int
    #: The tick's moment.
    at_ms: Optional[int]

    @property
    def time(self) -> Optional[int]:
        """The tick's moment."""
        return self["at_ms"]


class Tick(_Record):
    """One tick: its moment and prices, the venue's last and volume, MetaTrader's flags."""

    #: Its moment.
    time_ms: int
    #: The bid.
    bid: float
    #: The ask.
    ask: float
    #: The last price.
    last: float
    #: The volume.
    volume: float
    #: MetaTrader's flags.
    flags: int


class Candle(_Record):
    """A closed candle: its open time (UTC ms) and prices."""

    #: Its open time, UTC ms.
    time: int
    #: The open.
    open: float
    #: The high.
    high: float
    #: The low.
    low: float
    #: The close.
    close: float
    #: The volume.
    volume: float

    @property
    def time_ms(self) -> int:
        """Its open time, as a strategy's Bar names it."""
        return self["time"]


# ---- a record's reader: a value in, a record out, no client anywhere -------------------------------------


def read_position(value: Mapping[str, Any]) -> Position:
    """A position from the engine's answer, as a plain function of the value."""
    return Position(value)


def read_order(value: Mapping[str, Any]) -> Order:
    """A order from the engine's answer, as a plain function of the value."""
    return Order(value)


def read_account(value: Mapping[str, Any]) -> Account:
    """A account from the engine's answer, as a plain function of the value."""
    return Account(value)


def read_deal(value: Mapping[str, Any]) -> Deal:
    """A deal from the engine's answer, as a plain function of the value."""
    return Deal(value)


def read_event(value: Mapping[str, Any]) -> Event:
    """A event from the engine's answer, as a plain function of the value."""
    return Event(value)


def read_quote(value: Mapping[str, Any]) -> Quote:
    """A quote from the engine's answer, as a plain function of the value."""
    return Quote(value)


def read_tick(value: Mapping[str, Any]) -> Tick:
    """A tick from the engine's answer, as a plain function of the value."""
    return Tick(value)


def read_candle(value: Mapping[str, Any]) -> Candle:
    """A candle from the engine's answer, as a plain function of the value."""
    return Candle(value)


#: Every generated record kind, by name.
KINDS: Dict[str, type] = {
    "Position": Position,
    "Order": Order,
    "Account": Account,
    "Deal": Deal,
    "Event": Event,
    "Quote": Quote,
    "Tick": Tick,
    "Candle": Candle,
}

__all__ = ["Side", "OrderKind", "DealEntry", "DealReason", "Outcome", "Position", "Order", "Account", "Deal", "Event", "Quote", "Tick", "Candle", "read_position", "read_order", "read_account", "read_deal", "read_event", "read_quote", "read_tick", "read_candle", "KINDS"]
