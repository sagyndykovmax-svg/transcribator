import asyncio
import datetime as dt
import unittest
from unittest.mock import AsyncMock, Mock, patch

import bot
import deals
from deals import Ticket

DAY = dt.date(2026, 12, 27)


def ticket(price, destination="IST", one_way=True):
    return Ticket(destination, one_way, price, "2027-01-15")


class DealsTest(unittest.TestCase):
    def setUp(self):
        self.db = deals.open_db(":memory:")
        self.addCleanup(self.db.close)

    def history(self, days, price=200):
        for n in range(1, days + 1):
            deals.save_history(self.db, [ticket(price)], DAY - dt.timedelta(days=n))

    def find(self, *tickets, limit=0, drop=30, day=DAY):
        return deals.find_deals(self.db, list(tickets), day, limit, drop)

    def test_months_cross_year(self):
        self.assertEqual(deals.months_from(DAY, 3), ["2026-12", "2027-01", "2027-02"])

    def test_drop_needs_enough_history(self):
        self.history(6)
        self.assertEqual(self.find(ticket(50)), [])
        self.history(7)
        self.assertEqual(self.find(ticket(140))[0].usual, 200)
        self.assertEqual(self.find(ticket(141)), [])

    def test_one_way_history_does_not_judge_round_trip(self):
        self.history(10)
        self.assertEqual(self.find(ticket(50, one_way=False)), [])

    def test_limit_works_without_history(self):
        self.assertEqual(len(self.find(ticket(100), ticket(101, "ALA"), limit=100)), 1)

    def test_no_repeat_unless_cheaper_or_later(self):
        deals.mark_sent(self.db, self.find(ticket(100), limit=100), DAY)
        self.assertEqual(self.find(ticket(100), limit=100), [])
        self.assertEqual(len(self.find(ticket(95), limit=100)), 1)
        self.assertEqual(len(self.find(ticket(100), limit=100, day=DAY + dt.timedelta(7))), 1)

    def test_parse_skips_broken_items(self):
        good = {"destination": "IST", "price": 90, "departure_at": "2027-01-15T10:00:00+06:00"}
        got = deals.parse_tickets({"data": [good, {"price": 1}]}, True)
        self.assertEqual([(t.price, t.departure) for t in got], [(90, "2027-01-15")])

    def test_return_transfers_count(self):
        item = {"destination": "IST", "price": 90, "departure_at": "2027-01-15",
                "transfers": 0, "return_transfers": 1}
        self.assertEqual(deals.parse_tickets({"data": [item]}, False)[0].transfers, 1)

    def test_cyrillic_link_is_escaped_once(self):
        t = Ticket("НЫН", True, 22, "2027-01-09", link="/search/BSZНЫН1?a=x%7Cy&b=1")
        self.assertIn("/search/BSZ%D0%9D%D0%AB%D0%9D1?a=x%7Cy&amp;b=1", bot.format_ticket(t, {}))

    def test_fetch_survives_partial_failure_only(self):
        with patch.object(deals, "fetch_month",
                          side_effect=[deals.ApiError("x")] + [[ticket(90)]] * 11):
            self.assertEqual(deals.fetch_all("t", "BSZ", DAY), [ticket(90)])
        with patch.object(deals, "fetch_month", side_effect=deals.ApiError("x")):
            self.assertRaises(deals.ApiError, deals.fetch_all, "t", "BSZ", DAY)

    def test_domestic_flights_are_skipped(self):
        with patch.object(deals, "fetch_month",
                          return_value=[ticket(22, "НЫН"), ticket(40, "OSS"), ticket(90)]):
            self.assertEqual(deals.fetch_all("t", "BSZ", DAY), [ticket(90)])

    def test_token_only_in_header(self):
        response = Mock(status_code=200, json=lambda: {"success": True, "data": []})
        with patch.object(deals.requests, "get", return_value=response) as get:
            deals.fetch_month("secret", "BSZ", "2027-01", True)
        self.assertNotIn("secret", str(get.call_args.kwargs["params"]))
        self.assertEqual(get.call_args.kwargs["headers"], {"X-Access-Token": "secret"})

    def app(self):
        return Mock(bot=Mock(send_message=AsyncMock()), bot_data={
            "db": self.db, "owner": 1, "token": "t", "names": {"IST": "Стамбул"}})

    def test_check_sends_once(self):
        deals.set_setting(self.db, "limit", 100)
        app = self.app()
        with patch.object(deals, "fetch_all", return_value=[ticket(90)]):
            asyncio.run(bot.check(app))
            asyncio.run(bot.check(app))
        app.bot.send_message.assert_awaited_once()
        self.assertIn("Стамбул — $90", app.bot.send_message.await_args.args[1])

    def test_unsent_deal_is_retried(self):
        deals.set_setting(self.db, "limit", 100)
        app = self.app()
        app.bot.send_message.side_effect = [RuntimeError, None]
        with patch.object(deals, "fetch_all", return_value=[ticket(90)]):
            with self.assertRaises(RuntimeError):
                asyncio.run(bot.check(app))
            asyncio.run(bot.check(app))
        self.assertEqual(app.bot.send_message.await_count, 2)

    def test_new_limit_triggers_a_check(self):
        async def scenario():
            app = self.app()
            app.bot_data["wake"] = asyncio.Event()
            with patch.object(bot, "check", AsyncMock()) as check:
                watcher = asyncio.create_task(bot.watch(app))
                await asyncio.sleep(0.01)
                self.assertEqual(check.await_count, 1)
                await bot.cmd_limit(Mock(message=Mock(reply_text=AsyncMock())),
                                    Mock(args=["80"], bot_data=app.bot_data))
                await asyncio.sleep(0.01)
                self.assertEqual(check.await_count, 2)
                watcher.cancel()
        asyncio.run(scenario())
        self.assertEqual(deals.get_setting(self.db, "limit", 0), 80)

    def test_only_owner_is_answered(self):
        app = bot.build_app("1:a", "t", 42, ":memory:")
        self.addCleanup(app.bot_data["db"].close)
        from telegram import Chat, Message, MessageEntity, Update, User
        for user, expected in ((42, True), (7, False)):
            message = Message(1, dt.datetime.now(dt.timezone.utc), Chat(user, "private"),
                              from_user=User(user, "x", False), text="/top",
                              entities=[MessageEntity("bot_command", 0, 4)])
            message.set_bot(Mock(username="b"))
            handled = [h.check_update(Update(1, message=message)) for h in app.handlers[0]]
            self.assertEqual(any(h not in (None, False) for h in handled), expected)


if __name__ == "__main__":
    unittest.main()
