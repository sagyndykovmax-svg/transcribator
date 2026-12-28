"""Personal Telegram bot that watches for unusually cheap flights from Bishkek."""

import asyncio
import datetime as dt
import html
import logging
import os
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ParseMode
from telegram.error import TelegramError
from telegram.ext import Application, ApplicationBuilder, CommandHandler, ContextTypes, filters

import deals

HERE = Path(__file__).parent
# systemd sets STATE_DIRECTORY; a local run keeps the database next to the code
DATA_DIR = Path(os.getenv("STATE_DIRECTORY", HERE))
load_dotenv(HERE / ".env")

logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)
# httpx logs every request URL, which includes the bot token
logging.getLogger("httpx").setLevel(logging.WARNING)

ORIGIN = "BSZ"  # Bishkek; the API rejects the old code FRU
CHECK_EVERY = 4 * 60 * 60  # seconds
MAX_PER_MESSAGE = 10
DEFAULT_LIMIT = 100  # USD, 0 = off
DEFAULT_DROP = 30  # percent below the usual price
BISHKEK = dt.timezone(dt.timedelta(hours=6))

HELP = (
    "Слежу за дешёвыми билетами из Бишкека за границу на 6 месяцев вперёд, проверяю каждые 4 часа.\n\n"
    "/top — самые дешёвые билеты сейчас\n"
    "/limit 100 — сообщать обо всём не дороже $100 (/limit 0 — выключить)\n"
    "/drop 30 — сообщать, если цена на 30% ниже обычной\n\n"
    "Обычную цену узнаю сам, на это нужно минимум 7 дней наблюдений. "
    "До этого уведомления приходят только по /limit.\n\n"
    "Цены из кэша Aviasales: к моменту перехода билет может подорожать или исчезнуть."
)


def today() -> dt.date:
    return dt.datetime.now(BISHKEK).date()


def format_ticket(t: deals.Ticket, names: dict, usual: float | None = None) -> str:
    city = html.escape(names.get(t.destination, t.destination))
    dates = f"{t.departure} → {t.return_}" if t.return_ else t.departure
    details = [dates, "в одну сторону" if t.one_way else "туда-обратно"]
    if t.transfers is not None:
        details.append("прямой" if t.transfers == 0 else f"пересадок: {t.transfers}")
    text = f"<b>{city} — ${t.price:.0f}</b>"
    if usual and usual > t.price:
        text += f" (обычно ${usual:.0f}, −{100 * (1 - t.price / usual):.0f}%)"
    text += "\n" + html.escape(", ".join(details))
    if t.link:
        # Links can contain Cyrillic airport codes and already escaped parts
        url = deals.SITE_URL + quote(t.link, safe="/?&=%")
        text += f'\n<a href="{html.escape(url)}">Открыть на Aviasales</a>'
    return text


async def send(app: Application, text: str) -> None:
    await app.bot.send_message(app.bot_data["owner"], text, parse_mode=ParseMode.HTML,
                               disable_web_page_preview=True)


async def check(app: Application) -> None:
    db, day = app.bot_data["db"], today()
    if not app.bot_data["names"]:
        app.bot_data["names"] = await asyncio.to_thread(deals.fetch_city_names)
    tickets = await asyncio.to_thread(deals.fetch_all, app.bot_data["token"], ORIGIN, day)
    found = deals.find_deals(db, tickets, day,
                             deals.get_setting(db, "limit", DEFAULT_LIMIT),
                             deals.get_setting(db, "drop", DEFAULT_DROP))
    deals.save_history(db, tickets, day)
    logger.info("Checked: %d tickets, %d deals", len(tickets), len(found))
    # Whatever does not fit is not marked as sent, so it comes with the next check
    shown = found[:MAX_PER_MESSAGE]
    if shown:
        lines = [format_ticket(d.ticket, app.bot_data["names"], d.usual) for d in shown]
        await send(app, "✈️ Дешёвые билеты из Бишкека\n\n" + "\n\n".join(lines))
        deals.mark_sent(db, shown, day)


async def watch(app: Application) -> None:
    failing = False
    while True:
        try:
            await check(app)
            failing = False
        except Exception as e:
            logger.exception("Check failed")
            if not failing:  # tell the owner once per outage, not every 4 hours
                reason = str(e) if isinstance(e, deals.ApiError) else "внутренняя ошибка, см. лог"
                try:
                    await send(app, "Не удалось проверить цены: " + html.escape(reason))
                    failing = True
                except TelegramError:
                    logger.exception("Could not report the failure")
        wake = app.bot_data["wake"]
        try:
            await asyncio.wait_for(wake.wait(), CHECK_EVERY)
        except asyncio.TimeoutError:  # not the builtin before Python 3.11
            pass
        wake.clear()


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(HELP)
    context.bot_data["wake"].set()  # the bot could not write here before /start


async def cmd_show_id(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        f"Ваш Telegram ID: {update.effective_user.id}\n"
        "Впишите его в OWNER_ID и перезапустите бота "
        "(на сервере — ещё раз запустите install.sh)."
    )


async def cmd_top(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    data = context.bot_data
    try:
        tickets = await asyncio.to_thread(deals.fetch_all, data["token"], ORIGIN, today())
    except deals.ApiError as e:
        await update.message.reply_text(f"Не удалось получить цены: {e}")
        return
    if not tickets:
        await update.message.reply_text("Сейчас в кэше Aviasales нет билетов из Бишкека.")
        return
    await update.message.reply_text(
        "\n\n".join(format_ticket(t, data["names"]) for t in tickets[:MAX_PER_MESSAGE]),
        parse_mode=ParseMode.HTML, disable_web_page_preview=True)


def parse_number(args: list[str], low: int, high: int) -> int | None:
    if len(args) == 1 and args[0].isdecimal() and low <= int(args[0]) <= high:
        return int(args[0])
    return None


async def cmd_limit(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    db, value = context.bot_data["db"], parse_number(context.args, 0, 100_000)
    if value is None:
        current = deals.get_setting(db, "limit", DEFAULT_LIMIT)
        state = f"${current:.0f}" if current else "выключен"
        await update.message.reply_text(f"Порог сейчас: {state}. Изменить: /limit 100")
        return
    deals.set_setting(db, "limit", value)
    context.bot_data["wake"].set()
    await update.message.reply_text(
        f"Сообщу обо всём не дороже ${value}." if value else "Порог по цене выключен.")


async def cmd_drop(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    db, value = context.bot_data["db"], parse_number(context.args, 1, 99)
    if value is None:
        current = deals.get_setting(db, "drop", DEFAULT_DROP)
        await update.message.reply_text(f"Скидка сейчас: от {current:.0f}%. Изменить: /drop 30")
        return
    deals.set_setting(db, "drop", value)
    context.bot_data["wake"].set()
    await update.message.reply_text(f"Сообщу, если цена ниже обычной на {value}% и больше.")


async def start_watching(app: Application) -> None:
    try:
        await app.bot.set_my_commands([
            ("top", "Самые дешёвые билеты сейчас"),
            ("limit", "Порог цены, например /limit 100"),
            ("drop", "Скидка от обычной цены, например /drop 30"),
            ("help", "Как это работает"),
        ])
    except TelegramError:
        logger.exception("Could not set the command menu")
    app.bot_data["watcher"] = asyncio.create_task(watch(app))


async def stop_watching(app: Application) -> None:
    if watcher := app.bot_data.get("watcher"):
        watcher.cancel()


def build_app(bot_token: str, api_token: str, owner: int | None, db_path: str) -> Application:
    builder = ApplicationBuilder().token(bot_token)
    if owner is None:
        app = builder.build()
        app.add_handler(CommandHandler("start", cmd_show_id))
        return app
    app = builder.post_init(start_watching).post_stop(stop_watching).build()
    app.bot_data.update(owner=owner, token=api_token, db=deals.open_db(db_path), names={},
                        wake=asyncio.Event())
    only_owner = filters.User(owner) & filters.ChatType.PRIVATE
    for name, handler in [("start", cmd_start), ("help", cmd_start), ("top", cmd_top),
                          ("limit", cmd_limit), ("drop", cmd_drop)]:
        app.add_handler(CommandHandler(name, handler, filters=only_owner))
    return app


def main() -> None:
    bot_token = os.getenv("FLIGHTS_BOT_TOKEN")
    api_token = os.getenv("TRAVELPAYOUTS_TOKEN")
    owner = os.getenv("OWNER_ID")
    if not bot_token:
        raise SystemExit("FLIGHTS_BOT_TOKEN не задан")
    if owner and not api_token:
        raise SystemExit("TRAVELPAYOUTS_TOKEN не задан")
    build_app(bot_token, api_token or "", int(owner) if owner else None,
              str(DATA_DIR / "prices.db")).run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
