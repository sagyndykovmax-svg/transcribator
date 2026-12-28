"""Fetch cached Aviasales prices, keep their history and pick out unusually cheap tickets."""

import datetime as dt
import logging
import sqlite3
import statistics
from dataclasses import dataclass

import requests

logger = logging.getLogger(__name__)

API_URL = "https://api.travelpayouts.com/aviasales/v3/prices_for_dates"
CITIES_URL = "https://api.travelpayouts.com/data/ru/cities.json"
SITE_URL = "https://www.aviasales.com"

# Cities in Kyrgyzstan: domestic flights are always cheap and would crowd out the rest
DOMESTIC = {"BSZ", "OSS", "IKG", "IKU", "НЫН", "ДЖБ", "БАТ", "ИФА", "ТЛС", "КЗМ", "КРФ"}

MONTHS_AHEAD = 6
HISTORY_DAYS = 60       # how far back the "usual" price looks
MIN_HISTORY_DAYS = 7    # days of data needed before a price can be called unusual
REPEAT_DAYS = 7         # do not repeat an alert sooner than this...
REPEAT_DROP = 0.95      # ...unless the price fell by at least 5% more

SCHEMA = """
CREATE TABLE IF NOT EXISTS history (
    day TEXT, destination TEXT, one_way INTEGER, price REAL,
    PRIMARY KEY (day, destination, one_way));
CREATE TABLE IF NOT EXISTS alerts (
    destination TEXT, one_way INTEGER, price REAL, day TEXT,
    PRIMARY KEY (destination, one_way));
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value REAL);
"""


class ApiError(Exception):
    """The price source could not be read; the text is safe to show to the user."""


@dataclass(frozen=True)
class Ticket:
    destination: str
    one_way: bool
    price: float
    departure: str
    return_: str = ""
    transfers: int | None = None  # both directions together
    link: str = ""


@dataclass(frozen=True)
class Deal:
    ticket: Ticket
    usual: float | None  # None while there is not enough history


def open_db(path: str) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    return db


def get_setting(db, key: str, default: float) -> float:
    row = db.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row[0] if row else default


def set_setting(db, key: str, value: float) -> None:
    with db:
        db.execute("REPLACE INTO settings VALUES (?, ?)", (key, value))


def months_from(today: dt.date, count: int) -> list[str]:
    start = today.year * 12 + today.month - 1
    return [f"{m // 12}-{m % 12 + 1:02d}" for m in range(start, start + count)]


def count_transfers(item: dict) -> int | None:
    if item.get("transfers") is None:
        return None
    return item["transfers"] + (item.get("return_transfers") or 0)


def parse_tickets(payload: dict, one_way: bool) -> list[Ticket]:
    tickets = []
    for item in payload.get("data") or []:
        try:
            ticket = Ticket(
                destination=item["destination"],
                one_way=one_way,
                price=float(item["price"]),
                departure=item["departure_at"][:10],
                return_=(item.get("return_at") or "")[:10],
                transfers=count_transfers(item),
                link=item.get("link") or "",
            )
        except (KeyError, TypeError, ValueError):
            logger.warning("Skipping unexpected item with keys %s", sorted(item))
            continue
        if ticket.price > 0:
            tickets.append(ticket)
    return tickets


def fetch_month(token: str, origin: str, month: str, one_way: bool) -> list[Ticket]:
    params = {
        "origin": origin, "departure_at": month, "currency": "usd",
        "one_way": str(one_way).lower(), "unique": "true", "sorting": "price",
        "direct": "false", "limit": 1000, "page": 1,
    }
    try:
        # The token goes in a header so that it never ends up in logged URLs
        response = requests.get(API_URL, params=params,
                                headers={"X-Access-Token": token}, timeout=30)
    except requests.RequestException as e:
        raise ApiError(f"нет связи с Travelpayouts ({type(e).__name__})") from e
    if response.status_code in (401, 403):
        raise ApiError("Travelpayouts не принял токен, проверьте TRAVELPAYOUTS_TOKEN")
    if response.status_code != 200:
        logger.warning("HTTP %d: %s", response.status_code, response.text[:200])
        raise ApiError(f"Travelpayouts ответил кодом {response.status_code}")
    try:
        payload = response.json()
    except ValueError as e:
        raise ApiError("Travelpayouts прислал непонятный ответ") from e
    if not isinstance(payload, dict) or not payload.get("success", True):
        raise ApiError("Travelpayouts сообщил об ошибке в запросе")
    return parse_tickets(payload, one_way)


def cheapest_by_destination(tickets: list[Ticket]) -> list[Ticket]:
    best: dict[tuple, Ticket] = {}
    for t in tickets:
        key = (t.destination, t.one_way)
        if key not in best or t.price < best[key].price:
            best[key] = t
    return sorted(best.values(), key=lambda t: t.price)


def fetch_all(token: str, origin: str, today: dt.date) -> list[Ticket]:
    """Cheapest ticket abroad per destination and type. Fails only if every request failed."""
    tickets, error, succeeded = [], None, False
    for month in months_from(today, MONTHS_AHEAD):
        for one_way in (True, False):
            try:
                tickets += fetch_month(token, origin, month, one_way)
                succeeded = True
            except ApiError as e:
                logger.warning("%s, one_way=%s: %s", month, one_way, e)
                error = e
    if not succeeded:
        raise error
    return cheapest_by_destination([t for t in tickets if t.destination not in DOMESTIC])


def fetch_city_names() -> dict[str, str]:
    """City names are a nicety: without them the bot shows IATA codes."""
    try:
        response = requests.get(CITIES_URL, timeout=30)
        response.raise_for_status()
        return {c["code"]: c["name"] for c in response.json() if c.get("name")}
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as e:
        logger.warning("City names unavailable: %s", type(e).__name__)
        return {}


def usual_price(db, ticket: Ticket, today: dt.date) -> float | None:
    """Median of the daily minimums before today."""
    since = (today - dt.timedelta(days=HISTORY_DAYS)).isoformat()
    prices = [r[0] for r in db.execute(
        "SELECT price FROM history WHERE destination = ? AND one_way = ? "
        "AND day >= ? AND day < ?",
        (ticket.destination, ticket.one_way, since, today.isoformat()))]
    return statistics.median(prices) if len(prices) >= MIN_HISTORY_DAYS else None


def save_history(db, tickets: list[Ticket], today: dt.date) -> None:
    with db:
        db.executemany(
            "INSERT INTO history VALUES (?, ?, ?, ?) "
            "ON CONFLICT DO UPDATE SET price = min(price, excluded.price)",
            [(today.isoformat(), t.destination, t.one_way, t.price) for t in tickets])


def find_deals(db, tickets: list[Ticket], today: dt.date,
               limit: float, drop: float) -> list[Deal]:
    """Tickets at or below `limit` USD (0 = off) or `drop`% below their usual price."""
    deals = []
    repeat_since = (today - dt.timedelta(days=REPEAT_DAYS)).isoformat()
    for t in tickets:
        usual = usual_price(db, t, today)
        under_limit = limit > 0 and t.price <= limit
        dropped = usual is not None and t.price <= usual * (1 - drop / 100)
        if not (under_limit or dropped):
            continue
        last = db.execute(
            "SELECT price FROM alerts WHERE destination = ? AND one_way = ? AND day > ?",
            (t.destination, t.one_way, repeat_since)).fetchone()
        if last and t.price > last[0] * REPEAT_DROP:
            continue
        deals.append(Deal(t, usual))
    return deals


def mark_sent(db, deals: list[Deal], today: dt.date) -> None:
    with db:
        db.executemany(
            "REPLACE INTO alerts VALUES (?, ?, ?, ?)",
            [(d.ticket.destination, d.ticket.one_way, d.ticket.price, today.isoformat())
             for d in deals])
