# Beaver's Choice Paper Company - Multi-Agent Quoting & Ordering System

Reflection report. Companion files: `project_starter.py` (the single Python file),
`workflow_diagram.png` (architecture diagram), `test_results.csv` (evaluation on all 20 requests in
`quote_requests_sample.csv`), `business_advisor_report.txt` (output of the stand-out advisor agent),
`test_order_validation.py` (offline regression tests for the customer-facing output).

---

## 1. System overview

The system turns a free-text customer request ("200 sheets of A4 glossy paper, delivered by April 15")
into a priced, itemised, explainable reply, and - when the order can be supplied - books the sale and
keeps the warehouse stocked. It is built with **smolagents** (`ToolCallingAgent` + managed agents),
`gpt-4o-mini` through the Vocareum endpoint, SQLite via the starter's helper functions, and uses
**five agents**, the project maximum.

## 2. Workflow diagram explained

(See `workflow_diagram.png`.)

A request enters at the top. Before any agent runs, code reads the message into an **order record**: one
entry per requested line that keeps the customer's *original wording, quantity and unit* (for example
"500 reams of printer paper"), plus the delivery deadline and the request date. The **Orchestrator** is
the only agent that talks to the customer. It delegates, one step at a time, and the workers' tools work
on the order record, so no agent ever retypes (and possibly changes) a quantity:

| Step | Agent | Responsibility (not shared with any other agent) | Tools -> starter helpers used |
|---|---|---|---|
| - | **Orchestrator** | Sequence the workers, write the customer reply from the order summary, enforce customer-safe wording | none of its own; delegates |
| 1 | **Inventory agent** | Stock levels, delivery feasibility, supplier orders, replenishment | `check_inventory_for_order` -> `get_stock_level`, `get_supplier_delivery_date`, `get_cash_balance`; `restock_item` -> `create_transaction`, `get_cash_balance`, `get_supplier_delivery_date`; `get_inventory_snapshot` -> `get_all_inventory`; `reorder_low_stock` -> `get_stock_level`, `create_transaction` |
| 2 | **Quoting agent** | Prices only: catalogue price, volume discount, past-quote context | `find_similar_past_quotes` -> `search_quote_history`; `calculate_quote` -> pricing logic |
| 3 | **Sales agent** | Finalises the order: re-verifies stock, records the sale, returns the order reference and the itemised order summary for *every* line | `finalize_sale` -> `get_stock_level`, `create_transaction`; `get_financial_summary` -> `generate_financial_report`, `get_cash_balance` |
| 4 | Inventory agent again | Replenishment check after the sale | `reorder_low_stock` |
| end | **Business advisor** (stand-out) | After all requests, analyses transactions and request outcomes and recommends improvements; read-only | `get_financial_summary`, `get_transaction_overview`, `get_order_outcomes` |

All seven helper functions required by the rubric (`create_transaction`, `get_all_inventory`,
`get_stock_level`, `get_supplier_delivery_date`, `get_cash_balance`, `generate_financial_report`,
`search_quote_history`) are used inside tool definitions.

### Why this architecture

* **A manager plus three specialists mirrors the business.** The three jobs in the brief - inventory,
  quoting, finalising sales - have different data and different failure modes, so each gets its own
  agent with a short prompt and 2-4 tools. Small tool sets keep a small model (`gpt-4o-mini`) reliable.
* **Strict separation of duties.** The quoting agent cannot write transactions; the sales agent cannot
  set prices (it calls the same pricing function that produced the quote, so the customer is always
  charged what was quoted); the inventory agent never prices or sells. Responsibilities do not overlap.
* **Business rules live in the tools, not in the prompts.** Anything that must always be right is
  deterministic code: matching the customer's wording to an exact catalogue name, delivery-deadline
  feasibility (using the supplier lead-time tiers), the cash reserve, the volume-discount tiers and a
  second stock check at sale time. The LLMs decide *what to do next* and *how to explain it*; they cannot
  invent an item name, a price or a delivery date.
* **A supervisor loop for orchestration reliability.** Early test runs showed the orchestrator
  occasionally answering after the inventory check without quoting and selling the available lines. After
  a request, code checks the order record; if lines have no final outcome the request is re-run once with
  a reminder, and anything still unfinished is carried through by the same functions the tools call (a
  safety net, which also guarantees nothing is sold twice). In the final evaluation the re-run fired for
  6 of the 20 requests (9, 11, 14, 17, 18, 19) and the safety net for one (17).
* **The business advisor** is the fifth agent: it is outside the customer loop, runs once at the end
  and turns the transaction history into recommendations (stand-out suggestion in the brief).

### Data flow and decisions inside a request

1. *Reading the request (code):* every "<number> [unit] <product>" in the message becomes an order line
   with its original text, quantity and unit; dates, sizes (8.5"x11") and percentages are not mistaken
   for quantities. A message with no recognisable lines gets a polite request for clarification.
2. *Inventory check (no purchases):* every line is resolved to a catalogue item and converted to catalogue
   units, then gets one status - `available`, `needs_restock` (a supplier order placed today arrives before
   the deadline), or `declined` with a customer-friendly reason (not in our catalogue, cannot be delivered
   by the date, not available in that quantity, or the pack size is unknown).
3. *Units:* the catalogue prices paper per sheet. A **ream is converted explicitly - 1 ream = 500 sheets** -
   and the reply shows the conversion ("500 reams = 250,000 sheets"). Packs of unknown size (a "packet" of
   envelopes) are **not guessed**: the line is declined with a request for the number of single items.
4. *Restock:* only `needs_restock` lines are ordered, for the shortfall plus the item's minimum stock
   level (falling back to the bare shortfall if the larger order would arrive too late).
5. *Quote and sale:* the available lines are priced once, by one function, with the volume discount
   by total units: 5% from 500, 10% from 1,000, 15% from 5,000. The sale re-checks stock, writes one
   `sales` transaction per line and issues the order reference (`BC-<date>-<id>`). Subtotal - discount =
   total holds exactly, and equals the sales booked in the database.
6. *Partial orders:* a line is either supplied in the quantity asked or declined with a reason; the quantity
   is never silently changed. Available lines are still sold when others are declined (most requests
   contain at least one item we do not carry).
7. *Reply:* see the next section.

### Customer-facing output: transparent, complete and checked

A free-text LLM reply cannot be trusted to repeat numbers faithfully (an earlier version confirmed 600
reams when 500 were asked for, listed line amounts that did not add up to the stated total, and left
requested lines unmentioned). The reply is therefore built from, and checked against, what was executed:

* **Order summary from the records.** The sales agent returns an itemised summary generated from the order
  record: for each line "You asked for: <original wording>" followed by either "We confirm: <catalogue item>,
  quantity (and unit conversion), unit price, line amount" or "Not supplied: <reason>"; then subtotal,
  volume discount (with the reason) and total. The orchestrator wraps it in a greeting and closing.
* **Execution-based validation (`validate_customer_reply`).** Before a reply is sent it is compared with the
  records: every original line is restated with its own wording and quantity; declined lines give the
  recorded reason; unit conversions and close-match notes are shown; the order reference appears if and
  only if something was sold; every dollar amount is a recorded price, line amount, subtotal, discount or
  total (and the total is stated); every quantity next to a unit and every percentage comes from the request
  or the record.
* **Correction, then fallback.** If a reply fails, the orchestrator is told exactly what is wrong and gets one
  chance to rewrite it. If it still fails, the reply is written directly from the order records
  (`render_customer_reply`). The `reply_source` column of `test_results.csv` shows which path each reply took
  (`agents`, `agents_after_feedback` or `order_records`).
* **Privacy boundary kept.** `make_customer_safe` still removes any sentence mentioning supplier cost,
  margins, stock levels, cash or error text, and no personal data is used ("Dear Customer").
* **Close matches are disclosed.** If the catalogue item is only an approximation of the wording (for
  example "recycled cardstock" is supplied as Cardstock), the reply says so.
* **Regression tests.** `test_order_validation.py` (22 offline tests, no API key needed) covers requests 3, 5,
  7 and 8: quantity/unit preservation, price reconciliation, full line coverage and the A5 explanation, and
  checks that the old faulty replies are rejected by the validator.

## 3. Evaluation results (`test_results.csv`)

All 20 requests of `quote_requests_sample.csv` were processed in date order against one shared database.
`test_results.csv` has, per request: cash balance, inventory value, `order_status`, `line_outcomes`
(outcome of every requested line), `unfulfilled_items` (declined lines with their reasons), `reply_source`
and the customer `response`.

| Outcome | Requests | Count |
|---|---|---|
| Fully fulfilled | 1, 4, 5, 6, 10, 12 | 6 |
| Partially fulfilled (some lines sold, others declined with a reason) | 2, 3, 7, 8, 9, 11, 13, 14, 16, 17, 18, 19, 20 | 13 |
| Not fulfilled | 15 | 1 |

* **Cash balance changed in 19 of 20 requests** (rubric: at least 3). Cash went from $45,059.70 before the
  first request to $47,598.44 after the last (37 sales worth $11,908.33 against 34 supplier orders worth
  $9,369.59). Inventory value ended at $4,495.95.
* **19 requests ended in an order that was quoted and booked** (rubric: at least 3 fulfilled quotes), and
  14 requests contain declined lines, so not every request was fully fulfilled (rubric requirement).
* **Declined lines always come with a reason** (`unfulfilled_items`): sizes we do not stock (A3, A5),
  products not in the catalogue (balloons, tickets, cardboard), items that cannot arrive before the deadline
  (e.g. request 15: 10,000 sheets of A4 paper requested on April 12 for April 15, when the supplier needs 7
  days for orders over 1,000 units), and request 9's "50 packets of envelopes" (unknown pack size - the
  customer is asked for the number of single envelopes).
* **The four requests that exposed gaps in the reply checks** now read as follows. Request 3: "500 reams of
  printer paper" is kept as asked and shown as 500 reams = 250,000 sheets at $0.04 per sheet; the A3 line
  is declined with a reason. Request 5: lines $50.00 + $45.00 + $40.00 = $135.00, 10% discount -$13.50,
  total $121.50. Request 7: all four lines have an outcome (three confirmed, matte A3 declined). Request 8:
  the A5 colored paper line is declined with the reason; the other three are confirmed.
* **Checks run on the saved results** (all passed): every reply with an order reference has a unique
  reference (19 of 19); for every request date the totals stated in the replies equal the sales booked in
  the database; an automated scan of all 20 replies for internal terms (supplier, restock, cash, margin,
  stock levels, error text) found nothing; no transaction is dated after the last request.
* **Who wrote each reply** (`reply_source`): `agents` 1, `agents_after_feedback` 3, `order_records` 16.
  The agents' own wording often paraphrased the order summary (dropping the customer's original wording or
  the recorded reason), so the validator rejected it and, after one correction attempt, the reply was
  written from the order records. The replies are therefore correct and consistent, but mostly
  template-based; making the agents copy the summary reliably is listed under improvements.

### Strengths

* **Transparent replies.** Every reply states, per requested line, what the customer asked for in their own
  words, what is confirmed (item, quantity, unit price, amount) or why it cannot be supplied; then the
  order reference, subtotal, discount *and why it applies* ("15% because the order covers 260,000 units"),
  total and delivery date. Unit conversions and close-match substitutions are disclosed.
* **Replies are checked against what was executed.** Quantities, amounts, discount, total and line coverage
  are validated against the order record before sending; a reply that does not match is corrected or
  replaced, so the customer never sees a figure that was not recorded.
* **No internal leakage.** No reply shows costs, margins, stock counts, cash or error text, and no personal
  data is used - replies address "Dear Customer".
* **Correct, reproducible numbers.** Prices come from one pricing function; subtotal - discount = total
  exactly, and the cash movement equals revenue minus supplier spend.
* **Deadline realism.** The supplier lead-time tiers correctly decide that very large orders requested
  days before the deadline are declined instead of promised.
* **Resilience.** One failed LLM call cannot stop the batch; the supervisor loop and safety net recover from
  the orchestrator skipping a step, and an order can never be sold twice.

### Weaknesses seen in testing

* The orchestrator rarely produces an acceptable reply on its own (see `reply_source`), so most replies use
  the deterministic template; the wording is correct but uniform.
* LLM behaviour varies run to run: the exact mix of `reply_source` values and which requests needed a
  re-run differ between runs, while the outcome counts (6 fulfilled / 13 partial / 1 not fulfilled) were identical in all three full runs made.
* Supplier lead times mean that many large lines cannot be met when the request leaves only a few days.
* Sizes we do not stock (A3, A5) are declined outright rather than substituted, and a line is supplied in
  full or not at all (no partial quantity).
* A few partial orders reduce cash for that request because restocking and replenishment cost more than
  the small sale brings in on the same day.

## 4. Suggestions for further improvement

1. **Negotiating customer agent and substitutions.** Add a customer-facing agent that proposes
   alternatives (e.g. A4 instead of A3, a smaller first shipment) and asks for confirmation *before*
   booking a partial order. Today partial orders are booked automatically; a confirmation step would
   avoid selling customers something they only wanted as a complete set, and recover many of the 14
   requests that contain declined lines.
2. **Let the agents write more of the reply.** Return the order summary as structured data (Pydantic) and let
   the orchestrator add only a short personal opening and closing, so the validator passes more often and
   fewer replies fall back to the template.
3. **Partial quantities and split deliveries.** Offer the quantity that is available by the deadline and ship
   the remainder when the supplier delivers, instead of declining the whole line. Record stock arrival on
   the delivery date rather than the order date.
4. **Demand-driven reordering.** Use the quote and sales history (which the advisor already reads) to
   set per-item minimum stock levels and pre-order popular items (flyers, poster paper, cardstock were the
   best sellers) so that fewer requests hit supplier lead times.

## 5. Assumptions

* **A ream is 500 sheets** and is converted explicitly (shown to the customer). Rolls are the selling unit
  of streamers, washi tape and banner paper. Other pack units (packets, boxes) have an unknown size, so the
  customer is asked rather than the number being guessed.
* The starter data has one price per item; restock cost is modelled as 70% of the catalogue price so
  that supplying an order is profitable even with the largest discount (15%).
* A4 is the default paper size; A3 and A5 are not offered. A catalogue item that only approximates the
  customer's wording (e.g. "recycled cardstock" supplied as Cardstock) is supplied and the reply says so.
* Restock transactions are dated on the request date; delivery feasibility is checked with
  `get_supplier_delivery_date` against the customer's deadline (stock is counted from the order date).
* The delivery deadline is the first calendar date written in the customer's message.
* Order references are `BC-<request date>-<request number>`; they are generated by the system because the
  starter's transaction id is not unique.
* Cash reserve: restocking never takes the balance below $5,000.

## 6. How to run

```
pip install -r requirements.txt
# .env:  UDACITY_OPENAI_API_KEY=<your Vocareum key>
python project_starter.py                      # full evaluation (about 40 minutes)
python -m unittest test_order_validation -v    # offline regression tests, no API key needed
```
The evaluation re-creates the database, processes the 20 sample requests, prints the financial summary and
the advisor recommendations, and writes `test_results.csv` and `business_advisor_report.txt`.
