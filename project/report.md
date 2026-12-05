# Beaver's Choice Paper Company - Multi-Agent Quoting & Ordering System

Reflection report. Companion files: `project_starter.py` (the single Python file),
`workflow_diagram.png` (architecture diagram), `test_results.csv` (evaluation on all 20 requests in
`quote_requests_sample.csv`), `business_advisor_report.txt` (output of the stand-out advisor agent).

---

## 1. System overview

The system turns a free-text customer request ("200 sheets of A4 glossy paper, delivered by April 15")
into a priced, itemised, explainable reply, and - when the order can be supplied - books the sale and
keeps the warehouse stocked. It is built with **smolagents** (`ToolCallingAgent` + managed agents),
`gpt-4o-mini` through the Vocareum endpoint, SQLite via the starter's helper functions, and uses
**five agents**, the project maximum.

## 2. Workflow diagram explained

(See `workflow_diagram.png`.)

A request enters at the top and the **Orchestrator** is the only agent that sees it or answers the
customer. It extracts the order lines (`[{item, quantity}]`), the delivery deadline and the request
date, and then delegates, one step at a time, passing on only what each worker needs:

| Step | Agent | Responsibility (not shared with any other agent) | Tools -> starter helpers used |
|---|---|---|---|
| - | **Orchestrator** | Parse the request, sequence the workers, write the customer reply, enforce customer-safe wording | none of its own; delegates |
| 1 | **Inventory agent** | Stock levels, delivery feasibility, supplier orders, replenishment | `check_inventory_for_order` -> `get_stock_level`, `get_supplier_delivery_date`, `get_cash_balance`; `restock_item` -> `create_transaction`, `get_cash_balance`, `get_supplier_delivery_date`; `get_inventory_snapshot` -> `get_all_inventory`; `reorder_low_stock` -> `get_stock_level`, `create_transaction` |
| 2 | **Quoting agent** | Prices only: catalogue price, volume discount, past-quote context | `find_similar_past_quotes` -> `search_quote_history`; `calculate_quote` -> pricing logic |
| 3 | **Sales agent** | Finalises the order: re-verifies stock, records the sale, returns the order reference | `finalize_sale` -> `get_stock_level`, `create_transaction`; `get_financial_summary` -> `generate_financial_report`, `get_cash_balance` |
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
  occasionally answering after the inventory check without quoting and selling the available lines (and
  stock had already been bought). After a request, code now checks the request log; if lines were
  reported available but no sale exists, the request is re-run once with a reminder. It fired for 3 of
  the 20 evaluation requests (11, 18, 19).
* **The business advisor** is the fifth agent: it is outside the customer loop, runs once at the end
  and turns the transaction history into recommendations (stand-out suggestion in the brief).

### Data flow and decisions inside a request

1. *Inventory check (read-only):* every line is resolved to a catalogue item and gets one status -
   `in_stock`, `needs_restock` (a supplier order placed today arrives before the deadline),
   `cannot_meet_deadline`, `insufficient_funds` or `not_offered` (e.g. A3 paper, balloons, tickets).
2. *Restock:* only `needs_restock` lines are ordered, for the shortfall plus the item's minimum stock
   level (falling back to the bare shortfall if the larger order would arrive too late).
3. *Quote:* only available lines are priced. Volume discount by total units in the order: 5% from 500,
   10% from 1,000, 15% from 5,000 - consistent with the 10% bulk discounts seen in `quotes.csv`.
4. *Sale:* stock is re-checked, one `sales` transaction per line is written, an order reference
   (`BC-<date>-<id>`) is issued. This is what moves the cash balance.
5. *Partial orders:* unsupported or too-late lines are dropped and explained; the available lines are
   still sold (otherwise most requests, which contain at least one item we do not carry, would be lost).
6. *Reply:* the orchestrator writes the customer message; a code filter removes any sentence that
   mentions internal terms (supplier cost, restock, cash, tool/database errors).

## 3. Evaluation results (`test_results.csv`)

All 20 requests of `quote_requests_sample.csv` were processed in date order against one shared database.

| Outcome | Requests | Count |
|---|---|---|
| Fully fulfilled | 1, 4, 5, 6, 10, 12 | 6 |
| Partially fulfilled (some lines sold, others declined with a reason) | 2, 3, 7, 8, 9, 11, 14, 16, 17, 19, 20 | 11 |
| Not fulfilled | 13, 15, 18 | 3 |

* **Cash balance changed in 18 of 20 requests** (rubric: at least 3). Cash went from $45,059.70 before the
  first request to $46,063.18 after the last (30 sales worth $3,245.01 against 29 supplier orders worth
  $2,241.53). Inventory value ended at $4,519.35.
* **17 requests ended in a quote that was accepted and booked** (rubric: at least 3 fulfilled quotes).
* **Not everything was fulfilled, with reasons** in the `unfulfilled_items` column: request 15 asked for
  10,000 sheets of A4 paper with a three-day window (supplier needs 7 days for orders over 1,000 units),
  plus A3 paper and cardboard we do not sell; requests 13 and 18 asked for stock that could not arrive
  before the deadline.

### Strengths

* **Transparent replies.** Every reply states the order reference, per-line quantity, unit price and line
  total, the discount *and why it applies* ("15% because the order covers 10,463 units"), the delivery
  date, and a plain-language reason for every declined line (not in our catalogue / cannot be delivered
  by the date asked). Request 3 is a good example of a partial order handled clearly.
* **No internal leakage.** No reply shows costs, margins, stock counts, cash or error text; an automated
  scan of all 20 replies for those terms found nothing, and an error path returns a neutral fallback
  message rather than a stack trace. No personal data is used - replies address "Dear Customer".
* **Correct, reproducible numbers.** Prices come from one pricing function; the cash movement in the
  results equals revenue minus supplier spend exactly.
* **Deadline realism.** The supplier lead-time tiers correctly decide that very large orders requested
  days before the deadline are declined instead of promised.
* **Resilience.** One failed LLM call cannot stop the batch, and the supervisor loop recovers from the
  orchestrator skipping the sale.

### Weaknesses seen in testing

* LLM wording varies run to run (e.g. units such as "reams" are echoed from the request while prices are
  per unit), and the orchestrator needed the supervisor loop to be reliable.
* A few partial orders reduce cash for that request (e.g. request 11) because restocking and
  replenishment cost more than the small sale brings in on the same day.
* Sizes we do not stock (A3, A5) are declined outright rather than substituted.

## 4. Suggestions for further improvement

1. **Negotiating customer agent and substitutions.** Add a customer-facing agent that proposes
   alternatives (e.g. A4 instead of A3, a smaller first shipment) and asks for confirmation *before*
   booking a partial order. Today partial orders are booked automatically; a confirmation step would
   avoid selling customers something they only wanted as a complete set, and recover many of the 3
   unfulfilled and 11 partial requests.
2. **Split deliveries and lead-time-aware stock.** Stock orders are currently recorded on the order date
   and only the deadline check uses the supplier lead time. Record stock arrival on the delivery date and
   offer split shipments (ship what is in stock now, the rest when the supplier delivers) for deadlines
   that cannot be met in one piece.
3. **Demand-driven reordering.** Use the quote and sales history (which the advisor already reads) to
   set per-item minimum stock levels and pre-order popular items (flyers, poster paper, cardstock were the
   best sellers) so that fewer requests hit supplier lead times.
4. **Structured outputs and automated evaluation.** Return Pydantic-typed results between agents and
   add unit tests for the tools and a scorer for the 20 requests, so changes in prompts or model can be
   compared objectively instead of by reading replies.

## 5. Assumptions

* A "ream", "roll" or "packet" counts as one unit, matching how `quotes.csv` priced such requests.
* The starter data has one price per item; restock cost is modelled as 70% of the catalogue price so
  that supplying an order is profitable even with the largest discount (15%).
* A4 is the default paper size; A3 and A5 are not offered.
* Restock transactions are dated on the order date; delivery feasibility is checked with
  `get_supplier_delivery_date` against the customer's deadline.
* Cash reserve: restocking never takes the balance below $5,000.

## 6. How to run

```
pip install -r requirements.txt
pip install "smolagents[openai]"
# .env:  UDACITY_OPENAI_API_KEY=<your Vocareum key>
python project_starter.py
```

The run re-creates the database, processes the 20 sample requests (about 10 minutes), prints the
financial summary and the advisor recommendations, and writes `test_results.csv` and
`business_advisor_report.txt`.
