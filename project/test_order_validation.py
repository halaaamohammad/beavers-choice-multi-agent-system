"""
Regression tests for the customer-facing output of the Beaver's Choice system.

They run WITHOUT any LLM or API key: the order is processed with the same functions
the agents' tools call (parse -> check -> restock -> sale), on a throw-away database,
and the reply is then checked with validate_customer_reply.

Covers the four sample requests that exposed gaps in the customer replies:
  request 3 - quantity and unit preserved (500 reams stay 500 reams, converted openly)
  request 5 - itemised amounts, discount and total reconcile
  request 7 - every requested line has a stated outcome
  request 8 - the A5 line gets an explanation

Run:  python -m unittest test_order_validation -v
"""
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

import project_starter as ps

SAMPLE = pd.read_csv(Path(__file__).with_name("quote_requests_sample.csv"))

# The saved replies that the reviewer flagged (shortened), kept as regression inputs.
OLD_REPLY_3 = """Dear Customer,
- **Order Reference:** BC-20250404-28
  - **A4 paper:** 9,863 sheets - Line Total After Discount: $419.18
  - **Standard copy paper:** 600 reams - Line Total After Discount: $20.40
- **Discount Rate:** 15% (applied due to the total order covering 10,463 units)
- **Total Charged:** $439.58
We were unable to fulfill the request for A3 paper as it is not part of our catalogue."""

OLD_REPLY_5 = """Dear Customer,
Your order reference is BC-20250405-35.
- **500 sheets of 8.5"x11" colored paper**: $45.00 (after discount: $40.50)
- **300 sheets of cardstock in various colors**: $45.00 (after discount: $40.50)
- **200 rolls of decorative washi tape**: $40.00 (after discount: $36.00)
**Total Amount Due**: $80.75 (after applying a 5% volume discount)"""

OLD_REPLY_7 = """Dear Customer,
We have finalized your purchase of 300 poster boards (24" x 36")
- **Order Reference**: BC-20250407-46
- **Line Total**: $300.00
- **Total Amount Due**: $300.00
Unfortunately, we were unable to fulfill: **Matte A3 Paper**: 1000 sheets requested."""

OLD_REPLY_8 = """Dear Customer,
Your order reference BC-20250407-24:
- **Glossy Paper**: 500 sheets at $0.20 each, totaling $90.00 after a 10% discount.
- **Matte Paper**: 1000 sheets at $0.18 each, totaling $162.00 after a 10% discount.
- **Recycled Paper**: 3000 sheets at $0.08 each, totaling $216.00 after a 10% discount.
**Total Cost**: $468.00"""


def setUpModule():
    """Point the starter's helper functions at a fresh temporary database."""
    global _tmp
    _tmp = tempfile.TemporaryDirectory()
    ps.db_engine = create_engine(f"sqlite:///{_tmp.name}/test.db")


def tearDownModule():
    ps.db_engine.dispose()
    _tmp.cleanup()


def sample_request(number: int) -> tuple[str, str]:
    row = SAMPLE.iloc[number - 1]
    return row["request"], pd.to_datetime(row["request_date"], format="%m/%d/%y").strftime("%Y-%m-%d")


def process_without_llm(number: int) -> ps.OrderRecord:
    """Parse, check, restock and sell one sample request exactly as the tools would."""
    text, date = sample_request(number)
    ps.CURRENT_REQUEST["id"] = number
    order = ps.parse_customer_request(text, number, date)
    ps.ORDERS[number] = order
    ps._check_order(order)
    for line in order.lines_with("needs_restock"):
        ps._restock_line(order, line)
    ps._complete_sale(order)
    return order


class OrderTestCase(unittest.TestCase):
    def setUp(self):
        ps.init_database(ps.db_engine)
        ps.ORDERS.clear()
        ps.RESTOCK_ARRIVALS.clear()


class TestParsing(OrderTestCase):
    EXPECTED_LINES = {1: 3, 2: 3, 3: 3, 4: 2, 5: 3, 6: 3, 7: 4, 8: 4, 9: 3, 10: 2,
                      11: 2, 12: 3, 13: 2, 14: 3, 15: 3, 16: 3, 17: 5, 18: 3, 19: 3, 20: 3}

    def test_every_sample_request_yields_all_its_lines(self):
        for number, expected in self.EXPECTED_LINES.items():
            text, date = sample_request(number)
            order = ps.parse_customer_request(text, number, date)
            self.assertEqual(len(order.lines), expected, f"request {number}: {order.lines}")

    def test_deadline_is_read_from_the_message(self):
        text, date = sample_request(3)
        self.assertEqual(ps.parse_customer_request(text, 3, date).delivery_deadline, "2025-04-15")

    def test_original_wording_quantity_and_unit_are_kept(self):
        text, date = sample_request(3)
        a4, a3, printer = ps.parse_customer_request(text, 3, date).lines
        self.assertEqual((a4.original_quantity, a4.original_unit), (10000, "sheet"))
        self.assertEqual((printer.original_quantity, printer.original_unit), (500, "ream"))
        self.assertEqual(printer.original_text, "500 reams of printer paper")
        text, date = sample_request(5)
        self.assertEqual(ps.parse_customer_request(text, 5, date).lines[0].original_text,
                         '500 sheets of 8.5"x11" colored paper')

    def test_message_without_quantities_asks_for_clarification(self):
        order = ps.parse_customer_request("Hello, do you sell paper?", 99, "2025-04-01")
        self.assertEqual(order.lines, [])


class TestRequest3QuantityAndUnits(OrderTestCase):
    def test_reams_are_converted_openly_and_never_changed(self):
        order = process_without_llm(3)
        a4, a3, printer = order.lines
        self.assertEqual(a4.units_requested, 10000)          # not 9,863
        self.assertEqual(printer.original_quantity, 500)      # not 600
        self.assertEqual(printer.units_requested, 500 * ps.SHEETS_PER_REAM)
        self.assertIn("500 reams = 250,000 sheets", printer.conversion_note)
        self.assertEqual(a3.status, "declined")
        self.assertIn("A3", a3.reason)

    def test_copy_paper_is_priced_per_sheet_not_per_ream(self):
        order = process_without_llm(3)
        printer = order.lines[2]
        self.assertEqual(printer.unit_price, 0.04)
        self.assertEqual(printer.list_total, round(250000 * 0.04, 2))

    def test_rendered_reply_is_valid_and_states_the_conversion(self):
        order = process_without_llm(3)
        reply = ps.render_customer_reply(order)
        self.assertEqual(ps.validate_customer_reply(reply, order), [])
        self.assertIn("500 reams of printer paper", reply)
        self.assertIn("250,000 sheets", reply)
        self.assertIn("10,000 sheets of A4 paper", reply)

    def test_old_reply_is_rejected(self):
        order = process_without_llm(3)
        problems = ps.validate_customer_reply(OLD_REPLY_3, order)
        self.assertTrue(any("9,863" in p for p in problems), problems)
        self.assertTrue(any("600" in p for p in problems), problems)

    def test_unknown_pack_size_is_not_guessed(self):
        order = ps.parse_customer_request("I need 50 packets of envelopes by April 10, 2025.", 98,
                                          "2025-04-07")
        ps.ORDERS[98] = order
        ps._check_order(order)
        self.assertEqual(order.lines[0].status, "needs_clarification")
        self.assertIn("how many", order.lines[0].reason)


class TestRequest5Reconciliation(OrderTestCase):
    def test_lines_discount_and_total_reconcile(self):
        order = process_without_llm(5)
        sold = order.lines_with("sold")
        self.assertEqual(len(sold), 3)
        self.assertAlmostEqual(sum(l.list_total for l in sold), order.subtotal, places=2)
        self.assertAlmostEqual(order.subtotal - order.discount_amount, order.total, places=2)
        self.assertAlmostEqual(sum(l.line_total for l in sold), order.total, places=2)

    def test_total_matches_the_sales_booked_in_the_database(self):
        order = process_without_llm(5)
        booked = pd.read_sql("SELECT SUM(price) AS total FROM transactions "
                             "WHERE transaction_type = 'sales' AND transaction_date = :d",
                             ps.db_engine, params={"d": order.request_date})["total"].iloc[0]
        self.assertAlmostEqual(float(booked), order.total, places=2)

    def test_rendered_reply_is_valid(self):
        order = process_without_llm(5)
        self.assertEqual(ps.validate_customer_reply(ps.render_customer_reply(order), order), [])

    def test_old_reply_with_wrong_total_is_rejected(self):
        order = process_without_llm(5)
        problems = ps.validate_customer_reply(OLD_REPLY_5, order)
        self.assertTrue(any("80.75" in p for p in problems), problems)

    def test_discount_percentage_must_match_the_record(self):
        order = process_without_llm(5)
        percent = round(order.discount_rate * 100)
        reply = ps.render_customer_reply(order).replace(f"{percent}%", "12%")
        self.assertTrue(any("12%" in p for p in ps.validate_customer_reply(reply, order)))


class TestRequests7And8LineCoverage(OrderTestCase):
    def test_request_7_has_an_outcome_for_every_line(self):
        order = process_without_llm(7)
        self.assertEqual(len(order.lines), 4)
        self.assertNotIn("pending", [l.status for l in order.lines])
        reply = ps.render_customer_reply(order)
        self.assertEqual(ps.validate_customer_reply(reply, order), [])
        for line in order.lines:
            self.assertIn(line.original_text, reply)

    def test_request_7_reply_that_skips_lines_is_rejected(self):
        order = process_without_llm(7)
        problems = ps.validate_customer_reply(OLD_REPLY_7, order)
        self.assertTrue(any("glossy A4 paper" in p for p in problems), problems)
        self.assertTrue(any("heavyweight cardstock" in p for p in problems), problems)

    def test_request_8_a5_line_is_explained(self):
        order = process_without_llm(8)
        a5 = next(l for l in order.lines if "A5" in l.original_text)
        self.assertEqual(a5.status, "declined")
        reply = ps.render_customer_reply(order)
        self.assertIn("A5", reply)
        self.assertIn("Not supplied: We do not stock A5 paper", reply)
        self.assertEqual(ps.validate_customer_reply(reply, order), [])

    def test_request_8_old_reply_is_rejected(self):
        order = process_without_llm(8)
        problems = ps.validate_customer_reply(OLD_REPLY_8, order)
        self.assertTrue(any("A5 colored paper" in p for p in problems), problems)

    def test_a_close_match_is_disclosed(self):
        order = process_without_llm(4)   # "recycled cardstock" -> plain Cardstock
        cardstock = next(l for l in order.lines if "cardstock" in l.original_text)
        self.assertIn("recycled", cardstock.substitution_note)
        self.assertIn("'recycled' variant", ps.render_customer_reply(order))


class TestSafety(OrderTestCase):
    def test_nothing_is_sold_twice(self):
        order = process_without_llm(1)
        before = pd.read_sql("SELECT COUNT(*) AS n FROM transactions", ps.db_engine)["n"].iloc[0]
        ps._complete_sale(order)
        ps._ensure_order_processed(order)
        after = pd.read_sql("SELECT COUNT(*) AS n FROM transactions", ps.db_engine)["n"].iloc[0]
        self.assertEqual(before, after)

    def test_order_references_are_unique(self):
        refs = [process_without_llm(n).order_reference for n in (7, 8, 9)]   # all dated 2025-04-07
        self.assertEqual(len(set(refs)), 3, refs)

    def test_replenishment_is_dated_on_the_request_not_an_agent_supplied_date(self):
        order = process_without_llm(19)            # request 2025-04-15, deadline 2025-04-20
        ps.reorder_low_stock("2025-04-20")         # an agent passing the deadline by mistake
        dates = pd.read_sql("SELECT DISTINCT substr(transaction_date, 1, 10) AS d FROM transactions "
                            "WHERE transaction_date >= '2025-04-01'", ps.db_engine)["d"].tolist()
        self.assertEqual(dates, [order.request_date])

    def test_reply_with_internal_terms_is_cleaned_before_validation(self):
        reply = "Our supplier cost is low.\nThank you."
        self.assertNotIn("supplier", ps.make_customer_safe(reply))

    def test_fully_declined_order_has_no_order_reference(self):
        order = process_without_llm(15)
        self.assertEqual(order.lines_with("sold"), [])
        reply = ps.render_customer_reply(order)
        self.assertNotIn("BC-", reply)
        self.assertEqual(ps.validate_customer_reply(reply, order), [])


if __name__ == "__main__":
    unittest.main()
