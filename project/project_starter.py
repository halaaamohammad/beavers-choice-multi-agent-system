import pandas as pd
import numpy as np
import os
import time
import dotenv
import ast
from sqlalchemy.sql import text
from datetime import datetime, timedelta
from typing import Dict, List, Union
from sqlalchemy import create_engine, Engine

# Run from this file's folder so the CSV files and the database are found
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Create an SQLite database
db_engine = create_engine("sqlite:///munder_difflin.db")

# List containing the different kinds of papers 
paper_supplies = [
    # Paper Types (priced per sheet unless specified)
    {"item_name": "A4 paper",                         "category": "paper",        "unit_price": 0.05},
    {"item_name": "Letter-sized paper",              "category": "paper",        "unit_price": 0.06},
    {"item_name": "Cardstock",                        "category": "paper",        "unit_price": 0.15},
    {"item_name": "Colored paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Glossy paper",                     "category": "paper",        "unit_price": 0.20},
    {"item_name": "Matte paper",                      "category": "paper",        "unit_price": 0.18},
    {"item_name": "Recycled paper",                   "category": "paper",        "unit_price": 0.08},
    {"item_name": "Eco-friendly paper",               "category": "paper",        "unit_price": 0.12},
    {"item_name": "Poster paper",                     "category": "paper",        "unit_price": 0.25},
    {"item_name": "Banner paper",                     "category": "paper",        "unit_price": 0.30},
    {"item_name": "Kraft paper",                      "category": "paper",        "unit_price": 0.10},
    {"item_name": "Construction paper",               "category": "paper",        "unit_price": 0.07},
    {"item_name": "Wrapping paper",                   "category": "paper",        "unit_price": 0.15},
    {"item_name": "Glitter paper",                    "category": "paper",        "unit_price": 0.22},
    {"item_name": "Decorative paper",                 "category": "paper",        "unit_price": 0.18},
    {"item_name": "Letterhead paper",                 "category": "paper",        "unit_price": 0.12},
    {"item_name": "Legal-size paper",                 "category": "paper",        "unit_price": 0.08},
    {"item_name": "Crepe paper",                      "category": "paper",        "unit_price": 0.05},
    {"item_name": "Photo paper",                      "category": "paper",        "unit_price": 0.25},
    {"item_name": "Uncoated paper",                   "category": "paper",        "unit_price": 0.06},
    {"item_name": "Butcher paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Heavyweight paper",                "category": "paper",        "unit_price": 0.20},
    {"item_name": "Standard copy paper",              "category": "paper",        "unit_price": 0.04},
    {"item_name": "Bright-colored paper",             "category": "paper",        "unit_price": 0.12},
    {"item_name": "Patterned paper",                  "category": "paper",        "unit_price": 0.15},

    # Product Types (priced per unit)
    {"item_name": "Paper plates",                     "category": "product",      "unit_price": 0.10},  # per plate
    {"item_name": "Paper cups",                       "category": "product",      "unit_price": 0.08},  # per cup
    {"item_name": "Paper napkins",                    "category": "product",      "unit_price": 0.02},  # per napkin
    {"item_name": "Disposable cups",                  "category": "product",      "unit_price": 0.10},  # per cup
    {"item_name": "Table covers",                     "category": "product",      "unit_price": 1.50},  # per cover
    {"item_name": "Envelopes",                        "category": "product",      "unit_price": 0.05},  # per envelope
    {"item_name": "Sticky notes",                     "category": "product",      "unit_price": 0.03},  # per sheet
    {"item_name": "Notepads",                         "category": "product",      "unit_price": 2.00},  # per pad
    {"item_name": "Invitation cards",                 "category": "product",      "unit_price": 0.50},  # per card
    {"item_name": "Flyers",                           "category": "product",      "unit_price": 0.15},  # per flyer
    {"item_name": "Party streamers",                  "category": "product",      "unit_price": 0.05},  # per roll
    {"item_name": "Decorative adhesive tape (washi tape)", "category": "product", "unit_price": 0.20},  # per roll
    {"item_name": "Paper party bags",                 "category": "product",      "unit_price": 0.25},  # per bag
    {"item_name": "Name tags with lanyards",          "category": "product",      "unit_price": 0.75},  # per tag
    {"item_name": "Presentation folders",             "category": "product",      "unit_price": 0.50},  # per folder

    # Large-format items (priced per unit)
    {"item_name": "Large poster paper (24x36 inches)", "category": "large_format", "unit_price": 1.00},
    {"item_name": "Rolls of banner paper (36-inch width)", "category": "large_format", "unit_price": 2.50},

    # Specialty papers
    {"item_name": "100 lb cover stock",               "category": "specialty",    "unit_price": 0.50},
    {"item_name": "80 lb text paper",                 "category": "specialty",    "unit_price": 0.40},
    {"item_name": "250 gsm cardstock",                "category": "specialty",    "unit_price": 0.30},
    {"item_name": "220 gsm poster paper",             "category": "specialty",    "unit_price": 0.35},
]

# Given below are some utility functions you can use to implement your multi-agent system

def generate_sample_inventory(paper_supplies: list, coverage: float = 0.4, seed: int = 137) -> pd.DataFrame:
    """
    Generate inventory for exactly a specified percentage of items from the full paper supply list.

    This function randomly selects exactly `coverage` × N items from the `paper_supplies` list,
    and assigns each selected item:
    - a random stock quantity between 200 and 800,
    - a minimum stock level between 50 and 150.

    The random seed ensures reproducibility of selection and stock levels.

    Args:
        paper_supplies (list): A list of dictionaries, each representing a paper item with
                               keys 'item_name', 'category', and 'unit_price'.
        coverage (float, optional): Fraction of items to include in the inventory (default is 0.4, or 40%).
        seed (int, optional): Random seed for reproducibility (default is 137).

    Returns:
        pd.DataFrame: A DataFrame with the selected items and assigned inventory values, including:
                      - item_name
                      - category
                      - unit_price
                      - current_stock
                      - min_stock_level
    """
    # Ensure reproducible random output
    np.random.seed(seed)

    # Calculate number of items to include based on coverage
    num_items = int(len(paper_supplies) * coverage)

    # Randomly select item indices without replacement
    selected_indices = np.random.choice(
        range(len(paper_supplies)),
        size=num_items,
        replace=False
    )

    # Extract selected items from paper_supplies list
    selected_items = [paper_supplies[i] for i in selected_indices]

    # Construct inventory records
    inventory = []
    for item in selected_items:
        inventory.append({
            "item_name": item["item_name"],
            "category": item["category"],
            "unit_price": item["unit_price"],
            "current_stock": np.random.randint(200, 800),  # Realistic stock range
            "min_stock_level": np.random.randint(50, 150)  # Reasonable threshold for reordering
        })

    # Return inventory as a pandas DataFrame
    return pd.DataFrame(inventory)

def init_database(db_engine: Engine, seed: int = 137) -> Engine:    
    """
    Set up the Munder Difflin database with all required tables and initial records.

    This function performs the following tasks:
    - Creates the 'transactions' table for logging stock orders and sales
    - Loads customer inquiries from 'quote_requests.csv' into a 'quote_requests' table
    - Loads previous quotes from 'quotes.csv' into a 'quotes' table, extracting useful metadata
    - Generates a random subset of paper inventory using `generate_sample_inventory`
    - Inserts initial financial records including available cash and starting stock levels

    Args:
        db_engine (Engine): A SQLAlchemy engine connected to the SQLite database.
        seed (int, optional): A random seed used to control reproducibility of inventory stock levels.
                              Default is 137.

    Returns:
        Engine: The same SQLAlchemy engine, after initializing all necessary tables and records.

    Raises:
        Exception: If an error occurs during setup, the exception is printed and raised.
    """
    try:
        # ----------------------------
        # 1. Create an empty 'transactions' table schema
        # ----------------------------
        transactions_schema = pd.DataFrame({
            "id": [],
            "item_name": [],
            "transaction_type": [],  # 'stock_orders' or 'sales'
            "units": [],             # Quantity involved
            "price": [],             # Total price for the transaction
            "transaction_date": [],  # ISO-formatted date
        })
        transactions_schema.to_sql("transactions", db_engine, if_exists="replace", index=False)

        # Set a consistent starting date
        initial_date = datetime(2025, 1, 1).isoformat()

        # ----------------------------
        # 2. Load and initialize 'quote_requests' table
        # ----------------------------
        quote_requests_df = pd.read_csv("quote_requests.csv")
        quote_requests_df["id"] = range(1, len(quote_requests_df) + 1)
        quote_requests_df.to_sql("quote_requests", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 3. Load and transform 'quotes' table
        # ----------------------------
        quotes_df = pd.read_csv("quotes.csv")
        quotes_df["request_id"] = range(1, len(quotes_df) + 1)
        quotes_df["order_date"] = initial_date

        # Unpack metadata fields (job_type, order_size, event_type) if present
        if "request_metadata" in quotes_df.columns:
            quotes_df["request_metadata"] = quotes_df["request_metadata"].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )
            quotes_df["job_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("job_type", ""))
            quotes_df["order_size"] = quotes_df["request_metadata"].apply(lambda x: x.get("order_size", ""))
            quotes_df["event_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("event_type", ""))

        # Retain only relevant columns
        quotes_df = quotes_df[[
            "request_id",
            "total_amount",
            "quote_explanation",
            "order_date",
            "job_type",
            "order_size",
            "event_type"
        ]]
        quotes_df.to_sql("quotes", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 4. Generate inventory and seed stock
        # ----------------------------
        inventory_df = generate_sample_inventory(paper_supplies, seed=seed)

        # Seed initial transactions
        initial_transactions = []

        # Add a starting cash balance via a dummy sales transaction
        initial_transactions.append({
            "item_name": None,
            "transaction_type": "sales",
            "units": None,
            "price": 50000.0,
            "transaction_date": initial_date,
        })

        # Add one stock order transaction per inventory item
        for _, item in inventory_df.iterrows():
            initial_transactions.append({
                "item_name": item["item_name"],
                "transaction_type": "stock_orders",
                "units": item["current_stock"],
                "price": item["current_stock"] * item["unit_price"],
                "transaction_date": initial_date,
            })

        # Commit transactions to database
        pd.DataFrame(initial_transactions).to_sql("transactions", db_engine, if_exists="append", index=False)

        # Save the inventory reference table
        inventory_df.to_sql("inventory", db_engine, if_exists="replace", index=False)

        return db_engine

    except Exception as e:
        print(f"Error initializing database: {e}")
        raise

def create_transaction(
    item_name: str,
    transaction_type: str,
    quantity: int,
    price: float,
    date: Union[str, datetime],
) -> int:
    """
    This function records a transaction of type 'stock_orders' or 'sales' with a specified
    item name, quantity, total price, and transaction date into the 'transactions' table of the database.

    Args:
        item_name (str): The name of the item involved in the transaction.
        transaction_type (str): Either 'stock_orders' or 'sales'.
        quantity (int): Number of units involved in the transaction.
        price (float): Total price of the transaction.
        date (str or datetime): Date of the transaction in ISO 8601 format.

    Returns:
        int: The ID of the newly inserted transaction.

    Raises:
        ValueError: If `transaction_type` is not 'stock_orders' or 'sales'.
        Exception: For other database or execution errors.
    """
    try:
        # Convert datetime to ISO string if necessary
        date_str = date.isoformat() if isinstance(date, datetime) else date

        # Validate transaction type
        if transaction_type not in {"stock_orders", "sales"}:
            raise ValueError("Transaction type must be 'stock_orders' or 'sales'")

        # Prepare transaction record as a single-row DataFrame
        transaction = pd.DataFrame([{
            "item_name": item_name,
            "transaction_type": transaction_type,
            "units": quantity,
            "price": price,
            "transaction_date": date_str,
        }])

        # Insert the record into the database
        transaction.to_sql("transactions", db_engine, if_exists="append", index=False)

        # Fetch and return the ID of the inserted row
        result = pd.read_sql("SELECT last_insert_rowid() as id", db_engine)
        return int(result.iloc[0]["id"])

    except Exception as e:
        print(f"Error creating transaction: {e}")
        raise

def get_all_inventory(as_of_date: str) -> Dict[str, int]:
    """
    Retrieve a snapshot of available inventory as of a specific date.

    This function calculates the net quantity of each item by summing 
    all stock orders and subtracting all sales up to and including the given date.

    Only items with positive stock are included in the result.

    Args:
        as_of_date (str): ISO-formatted date string (YYYY-MM-DD) representing the inventory cutoff.

    Returns:
        Dict[str, int]: A dictionary mapping item names to their current stock levels.
    """
    # SQL query to compute stock levels per item as of the given date
    query = """
        SELECT
            item_name,
            SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END) as stock
        FROM transactions
        WHERE item_name IS NOT NULL
        AND transaction_date <= :as_of_date
        GROUP BY item_name
        HAVING stock > 0
    """

    # Execute the query with the date parameter
    result = pd.read_sql(query, db_engine, params={"as_of_date": as_of_date})

    # Convert the result into a dictionary {item_name: stock}
    return dict(zip(result["item_name"], result["stock"]))

def get_stock_level(item_name: str, as_of_date: Union[str, datetime]) -> pd.DataFrame:
    """
    Retrieve the stock level of a specific item as of a given date.

    This function calculates the net stock by summing all 'stock_orders' and 
    subtracting all 'sales' transactions for the specified item up to the given date.

    Args:
        item_name (str): The name of the item to look up.
        as_of_date (str or datetime): The cutoff date (inclusive) for calculating stock.

    Returns:
        pd.DataFrame: A single-row DataFrame with columns 'item_name' and 'current_stock'.
    """
    # Convert date to ISO string format if it's a datetime object
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # SQL query to compute net stock level for the item
    stock_query = """
        SELECT
            item_name,
            COALESCE(SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END), 0) AS current_stock
        FROM transactions
        WHERE item_name = :item_name
        AND transaction_date <= :as_of_date
    """

    # Execute query and return result as a DataFrame
    return pd.read_sql(
        stock_query,
        db_engine,
        params={"item_name": item_name, "as_of_date": as_of_date},
    )

def get_supplier_delivery_date(input_date_str: str, quantity: int) -> str:
    """
    Estimate the supplier delivery date based on the requested order quantity and a starting date.

    Delivery lead time increases with order size:
        - ≤10 units: same day
        - 11–100 units: 1 day
        - 101–1000 units: 4 days
        - >1000 units: 7 days

    Args:
        input_date_str (str): The starting date in ISO format (YYYY-MM-DD).
        quantity (int): The number of units in the order.

    Returns:
        str: Estimated delivery date in ISO format (YYYY-MM-DD).
    """
    # Debug log (comment out in production if needed)
    print(f"FUNC (get_supplier_delivery_date): Calculating for qty {quantity} from date string '{input_date_str}'")

    # Attempt to parse the input date
    try:
        input_date_dt = datetime.fromisoformat(input_date_str.split("T")[0])
    except (ValueError, TypeError):
        # Fallback to current date on format error
        print(f"WARN (get_supplier_delivery_date): Invalid date format '{input_date_str}', using today as base.")
        input_date_dt = datetime.now()

    # Determine delivery delay based on quantity
    if quantity <= 10:
        days = 0
    elif quantity <= 100:
        days = 1
    elif quantity <= 1000:
        days = 4
    else:
        days = 7

    # Add delivery days to the starting date
    delivery_date_dt = input_date_dt + timedelta(days=days)

    # Return formatted delivery date
    return delivery_date_dt.strftime("%Y-%m-%d")

def get_cash_balance(as_of_date: Union[str, datetime]) -> float:
    """
    Calculate the current cash balance as of a specified date.

    The balance is computed by subtracting total stock purchase costs ('stock_orders')
    from total revenue ('sales') recorded in the transactions table up to the given date.

    Args:
        as_of_date (str or datetime): The cutoff date (inclusive) in ISO format or as a datetime object.

    Returns:
        float: Net cash balance as of the given date. Returns 0.0 if no transactions exist or an error occurs.
    """
    try:
        # Convert date to ISO format if it's a datetime object
        if isinstance(as_of_date, datetime):
            as_of_date = as_of_date.isoformat()

        # Query all transactions on or before the specified date
        transactions = pd.read_sql(
            "SELECT * FROM transactions WHERE transaction_date <= :as_of_date",
            db_engine,
            params={"as_of_date": as_of_date},
        )

        # Compute the difference between sales and stock purchases
        if not transactions.empty:
            total_sales = transactions.loc[transactions["transaction_type"] == "sales", "price"].sum()
            total_purchases = transactions.loc[transactions["transaction_type"] == "stock_orders", "price"].sum()
            return float(total_sales - total_purchases)

        return 0.0

    except Exception as e:
        print(f"Error getting cash balance: {e}")
        return 0.0


def generate_financial_report(as_of_date: Union[str, datetime]) -> Dict:
    """
    Generate a complete financial report for the company as of a specific date.

    This includes:
    - Cash balance
    - Inventory valuation
    - Combined asset total
    - Itemized inventory breakdown
    - Top 5 best-selling products

    Args:
        as_of_date (str or datetime): The date (inclusive) for which to generate the report.

    Returns:
        Dict: A dictionary containing the financial report fields:
            - 'as_of_date': The date of the report
            - 'cash_balance': Total cash available
            - 'inventory_value': Total value of inventory
            - 'total_assets': Combined cash and inventory value
            - 'inventory_summary': List of items with stock and valuation details
            - 'top_selling_products': List of top 5 products by revenue
    """
    # Normalize date input
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # Get current cash balance
    cash = get_cash_balance(as_of_date)

    # Get current inventory snapshot
    inventory_df = pd.read_sql("SELECT * FROM inventory", db_engine)
    inventory_value = 0.0
    inventory_summary = []

    # Compute total inventory value and summary by item
    for _, item in inventory_df.iterrows():
        stock_info = get_stock_level(item["item_name"], as_of_date)
        stock = stock_info["current_stock"].iloc[0]
        item_value = stock * item["unit_price"]
        inventory_value += item_value

        inventory_summary.append({
            "item_name": item["item_name"],
            "stock": stock,
            "unit_price": item["unit_price"],
            "value": item_value,
        })

    # Identify top-selling products by revenue
    top_sales_query = """
        SELECT item_name, SUM(units) as total_units, SUM(price) as total_revenue
        FROM transactions
        WHERE transaction_type = 'sales' AND transaction_date <= :date
        GROUP BY item_name
        ORDER BY total_revenue DESC
        LIMIT 5
    """
    top_sales = pd.read_sql(top_sales_query, db_engine, params={"date": as_of_date})
    top_selling_products = top_sales.to_dict(orient="records")

    return {
        "as_of_date": as_of_date,
        "cash_balance": cash,
        "inventory_value": inventory_value,
        "total_assets": cash + inventory_value,
        "inventory_summary": inventory_summary,
        "top_selling_products": top_selling_products,
    }


def search_quote_history(search_terms: List[str], limit: int = 5) -> List[Dict]:
    """
    Retrieve a list of historical quotes that match any of the provided search terms.

    The function searches both the original customer request (from `quote_requests`) and
    the explanation for the quote (from `quotes`) for each keyword. Results are sorted by
    most recent order date and limited by the `limit` parameter.

    Args:
        search_terms (List[str]): List of terms to match against customer requests and explanations.
        limit (int, optional): Maximum number of quote records to return. Default is 5.

    Returns:
        List[Dict]: A list of matching quotes, each represented as a dictionary with fields:
            - original_request
            - total_amount
            - quote_explanation
            - job_type
            - order_size
            - event_type
            - order_date
    """
    conditions = []
    params = {}

    # Build SQL WHERE clause using LIKE filters for each search term
    for i, term in enumerate(search_terms):
        param_name = f"term_{i}"
        conditions.append(
            f"(LOWER(qr.response) LIKE :{param_name} OR "
            f"LOWER(q.quote_explanation) LIKE :{param_name})"
        )
        params[param_name] = f"%{term.lower()}%"

    # Combine conditions; fallback to always-true if no terms provided
    where_clause = " AND ".join(conditions) if conditions else "1=1"

    # Final SQL query to join quotes with quote_requests
    query = f"""
        SELECT
            qr.response AS original_request,
            q.total_amount,
            q.quote_explanation,
            q.job_type,
            q.order_size,
            q.event_type,
            q.order_date
        FROM quotes q
        JOIN quote_requests qr ON q.request_id = qr.id
        WHERE {where_clause}
        ORDER BY q.order_date DESC
        LIMIT {limit}
    """

    # Execute parameterized query
    with db_engine.connect() as conn:
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]

########################
########################
########################
# YOUR MULTI AGENT STARTS HERE
########################
########################
########################
#
# Beaver's Choice Paper Company - multi-agent quoting & ordering system
# Framework : smolagents (ToolCallingAgent + managed agents)
# Agents (5) : orchestrator, inventory_agent, quoting_agent, sales_agent,
#              business_advisor_agent
#
# How this part of the file is organised
#   1. Configuration and business rules
#   2. Catalogue matching (customer wording -> exact database item name)
#   3. Internal helpers (stock, pricing, restocking, request log)
#   4. Tools, grouped by the agent that owns them
#   5. Agent definitions + orchestration
#   6. Test harness (run_test_scenarios)

import json
import math
import re
from pathlib import Path
from typing import Any, Optional

from smolagents import OpenAIServerModel, ToolCallingAgent, tool

dotenv.load_dotenv()

# --------------------------------------------------------------------------
# 1. Configuration and business rules
# --------------------------------------------------------------------------

MODEL_ID = "gpt-4o-mini"
OPENAI_BASE_URL = "https://openai.vocareum.com/v1"

# Fraction of the catalogue (selling) price that the supplier charges us when
# we restock. Assumption: the starter data has a single price per item, so we
# model a 30% gross margin to keep restocking profitable.
SUPPLIER_COST_RATIO = 0.70

# Safety stock used for items that have no min_stock_level in the inventory table.
DEFAULT_MIN_STOCK_LEVEL = 100

# Never let a restock order push the cash balance below this reserve.
MIN_CASH_RESERVE = 5000.0

# Volume discount tiers: (minimum total units in the order, discount rate).
VOLUME_DISCOUNT_TIERS = [(5000, 0.15), (1000, 0.10), (500, 0.05)]

# Paper sizes the catalogue does not offer (A4 is our default size).
UNSUPPORTED_SIZES = {"a0", "a1", "a2", "a3", "a5", "a6"}

# Lookup of every sellable product by its exact database name.
CATALOG: dict[str, dict] = {item["item_name"]: item for item in paper_supplies}

# Bookkeeping that lets the test harness report on each request.
# RESTOCK_ARRIVALS: item_name -> date the latest restock reaches our warehouse.
# REQUEST_LOG:      request id -> what happened (lines sold / unavailable).
RESTOCK_ARRIVALS: dict[str, str] = {}
REQUEST_LOG: dict[int, dict] = {}
CURRENT_REQUEST: dict[str, Optional[int]] = {"id": None}


# --------------------------------------------------------------------------
# 2. Catalogue matching
# --------------------------------------------------------------------------
# Customers describe items loosely ("heavy cardstock (white)", "colorful poster
# paper"). resolve_catalog_item() maps that wording onto an exact catalogue name
# with a small, deterministic, idf-weighted token matcher, so the LLM agents can
# never invent an item name that would make a database transaction fail.

# Words that carry no product information.
_NOISE_TOKENS = {
    "sheet", "of", "in", "a", "an", "the", "for", "and", "with", "our", "your",
    "high", "quality", "various", "assorted", "color", "colour", "white", "sturdy",
    "pack", "packet", "ream", "roll", "piece", "a4", "size", "sized", "inch",
    "width", "biodegradable", "per", "heavy",
}
# Descriptive adjectives that are ignored when a real product word is present.
_MODIFIER_TOKENS = {"colored", "recycled", "bright"}
# Words that describe plain paper in general.
_GENERIC_TOKENS = {"paper", "printer", "printing", "standard", "copy", "plain"}

# Phrases that need an explicit mapping: (regex on the lower-cased text, item).
_PHRASE_SYNONYMS = [
    (r"\b24\s*\"?\s*x\s*36", "Large poster paper (24x36 inches)"),
    (r"washi", "Decorative adhesive tape (washi tape)"),
    (r"heavy(weight)?\s+card\s?stock", "Cardstock"),
    (r"\bposter\s*boards?\b", "Poster paper"),
]


def _normalize_tokens(text: str) -> list[str]:
    """Lower-case, strip punctuation/dimensions, stem plurals and drop noise words."""
    text = text.lower().replace("-", " ")
    text = re.sub(r"\d+(\.\d+)?\s*\"?\s*x\s*\d+(\.\d+)?\s*\"?", " ", text)  # 8.5"x11"
    text = re.sub(r"colou?rful|coloured", "colored", text)
    raw_tokens = re.findall(r"[a-z0-9]+", text)
    tokens = []
    for token in raw_tokens:
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]  # plates -> plate
        if token not in _NOISE_TOKENS:
            tokens.append(token)
    return tokens


_CATALOG_TOKENS = {name: _normalize_tokens(name) for name in CATALOG}
_DOCUMENT_FREQUENCY: dict[str, int] = {}
for _tokens in _CATALOG_TOKENS.values():
    for _token in set(_tokens):
        _DOCUMENT_FREQUENCY[_token] = _DOCUMENT_FREQUENCY.get(_token, 0) + 1


def _token_weight(token: str) -> float:
    """Inverse-document-frequency weight: rare words identify a product better."""
    return math.log(1 + len(CATALOG) / _DOCUMENT_FREQUENCY.get(token, 1))


def resolve_catalog_item(description: str) -> Optional[str]:
    """
    Map a customer's free-text item description to an exact catalogue item name.

    Args:
        description (str): Wording used by the customer, e.g. "A4 glossy paper".

    Returns:
        Optional[str]: The exact `item_name` from the catalogue, or None if the
        company does not sell anything that matches (e.g. balloons, A3 paper).
    """
    lowered = description.lower()

    # Sizes that we do not carry (A3, A5, ...) cannot be matched to our products.
    if any(re.search(rf"\b{size}\b", lowered) for size in UNSUPPORTED_SIZES):
        return None

    for pattern, item_name in _PHRASE_SYNONYMS:
        if re.search(pattern, lowered):
            return item_name

    tokens = _normalize_tokens(description)
    known = [t for t in tokens if t in _DOCUMENT_FREQUENCY]
    if not known:
        return None  # nothing we recognise: balloons, tickets, cardboard, ...

    # Plain-paper wording ("A4 white printer paper") -> our two generic papers.
    if all(t in _GENERIC_TOKENS for t in known):
        return "A4 paper" if re.search(r"\ba4\b", lowered) else "Standard copy paper"

    # Unknown words are treated as descriptive; modifiers are dropped when the
    # query also contains a real product word.
    without_modifiers = [t for t in known if t not in _MODIFIER_TOKENS]
    has_product_word = any(t not in _GENERIC_TOKENS for t in without_modifiers)
    query = without_modifiers if has_product_word else known
    query_set = set(query)
    query_weight = sum(_token_weight(t) for t in query_set)

    best_name, best_score = None, 0.0
    for name, item_tokens in _CATALOG_TOKENS.items():
        item_set = set(item_tokens)
        overlap = query_set & item_set
        if not overlap:
            continue
        overlap_weight = sum(_token_weight(t) for t in overlap)
        query_coverage = overlap_weight / query_weight
        item_coverage = overlap_weight / sum(_token_weight(t) for t in item_set)
        head_noun_match = 1.0 if query[-1] == item_tokens[-1] else 0.0
        score = 0.5 * query_coverage + 0.3 * item_coverage + 0.2 * head_noun_match
        if score > best_score:
            best_name, best_score = name, score

    return best_name if best_score >= 0.55 else None


# --------------------------------------------------------------------------
# 3. Internal helpers (used by the tools; not exposed to the LLMs directly)
# --------------------------------------------------------------------------

def _to_iso_date(value: Any) -> str:
    """Return a YYYY-MM-DD string for an ISO-like date string or datetime."""
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d")
    parsed = pd.to_datetime(str(value).split("T")[0], errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"Could not understand the date '{value}'. Use YYYY-MM-DD.")
    return parsed.strftime("%Y-%m-%d")


def _optional_date(value: Any) -> Optional[str]:
    """Like _to_iso_date but returns None for empty / unparseable deadlines."""
    if value in (None, "", "none", "None"):
        return None
    try:
        return _to_iso_date(value)
    except ValueError:
        return None


def _parse_order_lines(items_json: str) -> list[dict]:
    """
    Parse the JSON list of order lines the agents pass between each other.

    Accepts [{"item": "A4 paper", "quantity": 500}, ...] (also "item_name" or
    "description" for the name) and merges duplicate lines for the same item.
    """
    data = json.loads(items_json) if isinstance(items_json, str) else items_json
    if isinstance(data, dict):
        data = data.get("items", data.get("lines", [data]))

    lines: list[dict] = []
    for entry in data:
        description = entry.get("item") or entry.get("item_name") or entry.get("description")
        quantity = int(float(entry.get("quantity", entry.get("units", 0))))
        if description and quantity > 0:
            lines.append({"requested_as": str(description), "quantity": quantity})
    return lines


def _current_stock(item_name: str, as_of_date: str) -> int:
    """Units of an item on hand on a date, using the starter's get_stock_level."""
    return int(get_stock_level(item_name, as_of_date)["current_stock"].iloc[0])


def _min_stock_level(item_name: str) -> int:
    """Re-order threshold from the inventory table (default when not listed)."""
    row = pd.read_sql(
        "SELECT min_stock_level FROM inventory WHERE item_name = :n",
        db_engine,
        params={"n": item_name},
    )
    return int(row["min_stock_level"].iloc[0]) if not row.empty else DEFAULT_MIN_STOCK_LEVEL


def _volume_discount_rate(total_units: int) -> float:
    """Discount rate for an order with `total_units` units in total."""
    for minimum_units, rate in VOLUME_DISCOUNT_TIERS:
        if total_units >= minimum_units:
            return rate
    return 0.0


def _price_lines(lines: list[tuple[str, int]]) -> dict:
    """
    Price (item_name, quantity) pairs with the volume discount.

    Returns the priced lines, the discount rate, the total and a customer-friendly
    explanation. This is the single source of truth for prices: the quote and the
    final sale both call it, so the customer is always charged what was quoted.
    """
    total_units = sum(quantity for _, quantity in lines)
    rate = _volume_discount_rate(total_units)
    priced = []
    for item_name, quantity in lines:
        unit_price = CATALOG[item_name]["unit_price"]
        list_total = round(unit_price * quantity, 2)
        priced.append({
            "item_name": item_name,
            "quantity": quantity,
            "unit_price": unit_price,
            "line_total_before_discount": list_total,
            "line_total": round(list_total * (1 - rate), 2),
        })
    total = round(sum(line["line_total"] for line in priced), 2)
    if rate:
        explanation = (
            f"A {int(rate * 100)}% volume discount was applied because the order "
            f"covers {total_units:,} units in total."
        )
    else:
        explanation = (
            f"Standard catalogue prices apply; orders of {VOLUME_DISCOUNT_TIERS[-1][0]} "
            "units or more receive a volume discount."
        )
    return {"lines": priced, "discount_rate": rate, "total": total,
            "pricing_explanation": explanation}


def _ensure_inventory_row(item_name: str) -> None:
    """Make sure a restocked item exists in the `inventory` reference table."""
    exists = pd.read_sql(
        "SELECT 1 FROM inventory WHERE item_name = :n", db_engine, params={"n": item_name}
    )
    if exists.empty:
        item = CATALOG[item_name]
        pd.DataFrame([{
            "item_name": item_name,
            "category": item["category"],
            "unit_price": item["unit_price"],
            "current_stock": 0,
            "min_stock_level": DEFAULT_MIN_STOCK_LEVEL,
        }]).to_sql("inventory", db_engine, if_exists="append", index=False)


def _place_restock_order(item_name: str, quantity: int, order_date: str) -> dict:
    """
    Buy `quantity` units from the supplier if the cash reserve allows it.

    Uses get_cash_balance, get_supplier_delivery_date and create_transaction.
    """
    cost = round(quantity * CATALOG[item_name]["unit_price"] * SUPPLIER_COST_RATIO, 2)
    cash = get_cash_balance(order_date)
    if cost > cash - MIN_CASH_RESERVE:
        return {"status": "insufficient_funds", "item_name": item_name,
                "units": quantity, "supplier_cost": cost, "cash_available": round(cash, 2)}

    transaction_id = create_transaction(item_name, "stock_orders", quantity, cost, order_date)
    _ensure_inventory_row(item_name)
    delivery_date = get_supplier_delivery_date(order_date, quantity)
    RESTOCK_ARRIVALS[item_name] = delivery_date
    return {"status": "ordered", "item_name": item_name, "units": quantity,
            "supplier_cost": cost, "expected_delivery_date": delivery_date,
            "transaction_id": transaction_id}


def _record(event: str, payload: Any) -> None:
    """Append `payload` to the log of the request currently being processed."""
    request_id = CURRENT_REQUEST["id"]
    if request_id is None:
        return
    entry = REQUEST_LOG.setdefault(
        request_id, {"unavailable": [], "available": [], "sold": [], "total": 0.0,
                     "order_reference": None})
    if event == "available":
        if payload["item_name"] not in [l["item_name"] for l in entry["available"]]:
            entry["available"].append(payload)
    elif event == "unavailable":
        if payload["requested_as"] not in [l["requested_as"] for l in entry["unavailable"]]:
            entry["unavailable"].append(payload)
    elif event == "sold":
        entry["sold"].extend(payload["lines"])
        entry["total"] += payload["total"]
        entry["order_reference"] = payload["order_reference"]


# --------------------------------------------------------------------------
# 4a. Tools for the INVENTORY agent
# --------------------------------------------------------------------------

@tool
def check_inventory_for_order(items_json: str, request_date: str, delivery_deadline: str = "") -> dict:
    """
    Check, line by line, whether a customer's order can be supplied by the deadline.
    This is read-only: it does not buy anything.

    For every line it reports one status: "in_stock" (enough stock now),
    "needs_restock" (a supplier order placed today arrives before the deadline),
    "cannot_meet_deadline" (the supplier would arrive too late),
    "insufficient_funds" (the restock would break our cash reserve) or
    "not_offered" (we do not sell this product).

    Args:
        items_json: JSON list of order lines, e.g. '[{"item": "A4 glossy paper", "quantity": 200}]'.
        request_date: Date of the customer request, YYYY-MM-DD.
        delivery_deadline: Date the customer needs the goods by, YYYY-MM-DD ("" if none).

    Returns:
        A dict with one entry per line (canonical item_name, status, reorder_quantity
        and expected_delivery_date when a restock is needed).
    """
    date = _to_iso_date(request_date)
    deadline = _optional_date(delivery_deadline)
    cash = get_cash_balance(date)
    committed_cost = 0.0
    report = []

    for line in _parse_order_lines(items_json):
        item_name = resolve_catalog_item(line["requested_as"])
        entry = {"requested_as": line["requested_as"], "quantity": line["quantity"]}

        if item_name is None:
            entry.update(status="not_offered",
                         reason="This product is not part of our catalogue.")
            _record("unavailable", entry.copy())
            report.append(entry)
            continue

        stock = _current_stock(item_name, date)
        entry.update(item_name=item_name)

        if stock >= line["quantity"]:
            entry.update(status="in_stock", expected_delivery_date=date)
            _record("available", {"item_name": item_name, "quantity": line["quantity"]})
            report.append(entry)
            continue

        shortfall = line["quantity"] - stock
        # Prefer to order the shortfall plus safety stock; fall back to the bare
        # shortfall if the larger order would arrive after the deadline.
        for reorder_quantity in (shortfall + _min_stock_level(item_name), shortfall):
            arrival = get_supplier_delivery_date(date, reorder_quantity)
            if deadline is None or arrival <= deadline:
                break
        else:
            entry.update(status="cannot_meet_deadline", expected_delivery_date=arrival,
                         reason=f"We could not deliver this item by {deadline}.")
            _record("unavailable", entry.copy())
            report.append(entry)
            continue

        cost = round(reorder_quantity * CATALOG[item_name]["unit_price"] * SUPPLIER_COST_RATIO, 2)
        if committed_cost + cost > cash - MIN_CASH_RESERVE:
            entry.update(status="insufficient_funds",
                         reason="This item is not available in the quantity requested.")
            _record("unavailable", entry.copy())
        else:
            committed_cost += cost
            entry.update(status="needs_restock", reorder_quantity=reorder_quantity,
                         expected_delivery_date=arrival)
            _record("available", {"item_name": item_name, "quantity": line["quantity"]})
        report.append(entry)

    return {"request_date": date, "delivery_deadline": deadline, "lines": report}


@tool
def restock_item(item_description: str, quantity: int, request_date: str) -> dict:
    """
    Place a supplier order (stock_orders transaction) to replenish one item.
    Call it only for lines that check_inventory_for_order marked "needs_restock",
    using that line's reorder_quantity.

    Args:
        item_description: The item name (the canonical item_name from the check is best).
        quantity: Number of units to order from the supplier.
        request_date: Date the order is placed, YYYY-MM-DD.

    Returns:
        A dict with status "ordered" (plus expected_delivery_date and transaction_id),
        "insufficient_funds" or "not_offered".
    """
    item_name = resolve_catalog_item(item_description)
    if item_name is None:
        return {"status": "not_offered", "item_description": item_description}
    return _place_restock_order(item_name, int(quantity), _to_iso_date(request_date))


@tool
def get_inventory_snapshot(as_of_date: str) -> dict:
    """
    Summarise current stock for every item and flag items below their re-order level.

    Args:
        as_of_date: Date of the snapshot, YYYY-MM-DD.

    Returns:
        A dict with the number of items in stock, total units, the stock per item
        and the list of items that are below their minimum stock level.
    """
    date = _to_iso_date(as_of_date)
    stock = {name: int(units) for name, units in get_all_inventory(date).items()}
    low_stock = [
        {"item_name": name, "units": units, "min_stock_level": _min_stock_level(name)}
        for name, units in stock.items() if units < _min_stock_level(name)
    ]
    return {"as_of_date": date, "items_in_stock": len(stock),
            "total_units": sum(stock.values()), "stock": stock, "low_stock_items": low_stock}


@tool
def reorder_low_stock(as_of_date: str) -> dict:
    """
    Replenishment check: for every stocked item below its minimum stock level,
    order enough units to get back to twice the minimum (subject to the cash reserve).

    Args:
        as_of_date: Date of the check, YYYY-MM-DD.

    Returns:
        A dict listing the supplier orders that were placed and those skipped.
    """
    date = _to_iso_date(as_of_date)
    inventory_items = pd.read_sql("SELECT item_name, min_stock_level FROM inventory", db_engine)
    placed, skipped = [], []
    for _, row in inventory_items.iterrows():
        name, minimum = row["item_name"], int(row["min_stock_level"])
        units = _current_stock(name, date)
        if units < minimum:
            result = _place_restock_order(name, 2 * minimum - units, date)
            (placed if result["status"] == "ordered" else skipped).append(result)
    return {"as_of_date": date, "orders_placed": placed, "orders_skipped": skipped}


# --------------------------------------------------------------------------
# 4b. Tools for the QUOTING agent
# --------------------------------------------------------------------------

@tool
def find_similar_past_quotes(search_terms: list[str]) -> list:
    """
    Search historical quotes for orders similar to the current request.
    Use one to three short keywords such as an item name, an event type or an order size.

    Args:
        search_terms: Keywords, e.g. ["cardstock", "ceremony"]. A quote must match all of them.

    Returns:
        Up to 5 past quotes (total_amount, order_size, event_type, short explanation).
    """
    matches = search_quote_history([str(term) for term in search_terms], limit=5)
    return [{
        "total_amount": match["total_amount"],
        "order_size": match["order_size"],
        "event_type": match["event_type"],
        "explanation": str(match["quote_explanation"])[:280],
    } for match in matches]


@tool
def calculate_quote(items_json: str, request_date: str) -> dict:
    """
    Price an order with catalogue prices and the volume discount.
    Only quote lines that the inventory agent reported as available.

    Args:
        items_json: JSON list of order lines, e.g. '[{"item": "Cardstock", "quantity": 100}]'.
        request_date: Date of the customer request, YYYY-MM-DD.

    Returns:
        A dict with the priced lines, discount_rate, total and a customer-friendly
        pricing_explanation. Lines that are not in the catalogue are listed separately.
    """
    _to_iso_date(request_date)
    merged: dict[str, int] = {}
    not_offered = []
    for line in _parse_order_lines(items_json):
        item_name = resolve_catalog_item(line["requested_as"])
        if item_name is None:
            not_offered.append(line["requested_as"])
        else:
            merged[item_name] = merged.get(item_name, 0) + line["quantity"]
    quote = _price_lines(list(merged.items()))
    quote["not_offered"] = not_offered
    return quote


# --------------------------------------------------------------------------
# 4c. Tools for the SALES agent (also used by the business advisor)
# --------------------------------------------------------------------------

@tool
def finalize_sale(items_json: str, request_date: str, delivery_deadline: str = "") -> dict:
    """
    Complete the sale: re-verify stock for each line, price the order and record one
    'sales' transaction per line (this is what changes the cash balance).
    Lines without enough stock are not sold and are reported back with a reason.

    Args:
        items_json: JSON list of the order lines to sell, e.g. '[{"item": "Cardstock", "quantity": 100}]'.
        request_date: Date of the sale, YYYY-MM-DD.
        delivery_deadline: Date the customer needs the goods by, YYYY-MM-DD ("" if none).

    Returns:
        A dict with status "completed" or "nothing_sold", the order_reference, the sold
        lines with prices, the total charged, the delivery date and any lines not sold.
    """
    date = _to_iso_date(request_date)
    deadline = _optional_date(delivery_deadline)

    sellable: dict[str, int] = {}
    not_sold = []
    for line in _parse_order_lines(items_json):
        item_name = resolve_catalog_item(line["requested_as"])
        if item_name is None:
            not_sold.append({"requested_as": line["requested_as"],
                             "reason": "This product is not part of our catalogue."})
            continue
        wanted = sellable.get(item_name, 0) + line["quantity"]
        if _current_stock(item_name, date) < wanted:
            not_sold.append({"requested_as": line["requested_as"],
                             "reason": "This item is not available in the quantity requested."})
            continue
        sellable[item_name] = wanted

    if not sellable:
        return {"status": "nothing_sold", "lines_not_sold": not_sold}

    # Goods that were just restocked can only ship once the supplier delivers.
    delivery_date = max([date] + [RESTOCK_ARRIVALS[name] for name in sellable
                                  if name in RESTOCK_ARRIVALS and RESTOCK_ARRIVALS[name] >= date])
    if deadline and delivery_date > deadline:
        return {"status": "nothing_sold",
                "lines_not_sold": [{"requested_as": name,
                                    "reason": f"We could not deliver this item by {deadline}."}
                                   for name in sellable]}

    priced = _price_lines(list(sellable.items()))
    transaction_ids = [
        create_transaction(line["item_name"], "sales", line["quantity"], line["line_total"], date)
        for line in priced["lines"]
    ]
    order_reference = f"BC-{date.replace('-', '')}-{transaction_ids[0]}"
    result = {
        "status": "completed", "order_reference": order_reference,
        "lines_sold": priced["lines"], "discount_rate": priced["discount_rate"],
        "pricing_explanation": priced["pricing_explanation"],
        "total_charged": priced["total"], "ready_to_ship_on": delivery_date,
        "delivery_date": deadline or delivery_date,
        "lines_not_sold": not_sold,
    }
    _record("sold", {"lines": priced["lines"], "total": priced["total"],
                     "order_reference": order_reference})
    return result


@tool
def get_financial_summary(as_of_date: str) -> dict:
    """
    Internal financial overview: cash, inventory value, total assets and best sellers.
    Never share these figures with customers.

    Args:
        as_of_date: Date of the report, YYYY-MM-DD.

    Returns:
        A dict with cash_balance, inventory_value, total_assets and top_selling_products.
    """
    date = _to_iso_date(as_of_date)
    report = generate_financial_report(date)
    return {
        "as_of_date": date,
        "cash_balance": round(get_cash_balance(date), 2),
        "inventory_value": round(float(report["inventory_value"]), 2),
        "total_assets": round(float(report["total_assets"]), 2),
        "top_selling_products": [
            {"item_name": p["item_name"], "units": int(p["total_units"]),
             "revenue": round(float(p["total_revenue"]), 2)}
            for p in report["top_selling_products"]
            if p["item_name"] is not None and not pd.isna(p["total_units"])  # skip opening-cash row
        ],
    }


# --------------------------------------------------------------------------
# 4d. Tools for the BUSINESS ADVISOR agent
# --------------------------------------------------------------------------

@tool
def get_order_outcomes() -> dict:
    """
    Outcome of every customer request processed so far: fulfilled, partially
    fulfilled or not fulfilled, with the reasons lines could not be supplied.

    Returns:
        A dict with counts per outcome, the reasons for unavailable lines and the revenue.
    """
    return summarize_request_log()


@tool
def get_transaction_overview(as_of_date: str) -> dict:
    """
    Aggregate view of the transactions table: sales revenue and supplier spend.

    Args:
        as_of_date: Date of the report, YYYY-MM-DD.

    Returns:
        A dict with revenue, supplier spend, the number of sales and restock orders and
        the items that were restocked most often.
    """
    date = _to_iso_date(as_of_date)
    transactions = pd.read_sql(
        "SELECT * FROM transactions WHERE transaction_date <= :d AND transaction_date > '2025-01-01T23'",
        db_engine, params={"d": date})
    sales = transactions[transactions["transaction_type"] == "sales"]
    orders = transactions[transactions["transaction_type"] == "stock_orders"]
    restock_counts = orders["item_name"].value_counts().head(5)
    return {
        "as_of_date": date,
        "sales_transactions": int(len(sales)),
        "sales_revenue": round(float(sales["price"].sum()), 2),
        "restock_orders": int(len(orders)),
        "supplier_spend": round(float(orders["price"].sum()), 2),
        "most_restocked_items": {k: int(v) for k, v in restock_counts.items()},
    }


def summarize_request_log() -> dict:
    """Aggregate REQUEST_LOG into outcome counts (used by a tool and the harness)."""
    outcomes = {"fulfilled": 0, "partially_fulfilled": 0, "not_fulfilled": 0}
    reasons: dict[str, int] = {}
    revenue = 0.0
    for entry in REQUEST_LOG.values():
        outcomes[request_status(entry)] += 1
        revenue += entry["total"]
        for line in entry["unavailable"]:
            reasons[line["reason"]] = reasons.get(line["reason"], 0) + 1
    return {"requests": outcomes, "unavailable_reasons": reasons, "revenue": round(revenue, 2)}


def request_status(entry: Optional[dict]) -> str:
    """Classify a REQUEST_LOG entry as fulfilled / partially_fulfilled / not_fulfilled."""
    if not entry or not entry["sold"]:
        return "not_fulfilled"
    return "partially_fulfilled" if entry["unavailable"] else "fulfilled"


# --------------------------------------------------------------------------
# 5. Agents and orchestration
# --------------------------------------------------------------------------

INVENTORY_INSTRUCTIONS = """
You are the Inventory Agent of Beaver's Choice Paper Company. You own stock levels and
supplier orders - nothing else (no prices, no sales).

When asked to check an order:
1. Call check_inventory_for_order ONCE with all lines, the request date and the deadline.
2. For every line whose status is "needs_restock", call restock_item with the item_name and
   that line's reorder_quantity (and the request date). Never restock other lines.
3. Report back to the manager, for each line: the requested wording, the exact item_name,
   the quantity, and ONE final status - "available" (with expected delivery date) or
   "unavailable" (with the reason). Finish with a list "AVAILABLE LINES" as JSON in the same
   format as the input. Do not mention stock counts, supplier orders or restocking in the
   report: the manager only needs to know what can be delivered.
When asked for a replenishment check, call reorder_low_stock and summarise the result.
When asked about stock levels, use get_inventory_snapshot.
Use only the item names the tools return. Do not guess.
"""

QUOTING_INSTRUCTIONS = """
You are the Quoting Agent of Beaver's Choice Paper Company. You only produce prices.

When asked to quote an order:
1. Call find_similar_past_quotes with one to three keywords (e.g. an item and the event type)
   to see how similar orders were priced before.
2. Call calculate_quote ONCE with the available lines and the request date. Use its prices
   exactly; never invent or change a price.
3. Report: each line (item, quantity, unit price, line total), the discount and why it
   applies, and the total. Mention past quotes only as general background, never quote
   another customer's details.
"""

SALES_INSTRUCTIONS = """
You are the Sales Agent of Beaver's Choice Paper Company. You finalise orders in the
database - you do not set prices and you do not manage stock.

When asked to finalise an order:
1. Call finalize_sale ONCE with the available lines, the request date and the deadline.
2. Call get_financial_summary once with the request date to confirm the sale was booked.
3. Report to the manager: the order_reference, every line sold with its line total, the
   discount, the total charged, the delivery date, and any line that could not be sold with
   its reason. Do not report cash or inventory figures (they are internal).
"""

ADVISOR_INSTRUCTIONS = """
You are the Business Advisor Agent of Beaver's Choice Paper Company. You analyse what the
sales desk did and recommend improvements. You do not talk to customers or change data.
Call get_financial_summary, get_transaction_overview and get_order_outcomes, then give five
or fewer concrete, evidence-based recommendations to improve efficiency and revenue
(e.g. products to stock, discount policy, supplier lead times). Cite the numbers you used.
"""

ORCHESTRATOR_INSTRUCTIONS = """
You are the Orchestrator of the Beaver's Choice Paper Company sales desk. Customers send a
text request that ends with "(Date of request: YYYY-MM-DD)". You coordinate three team
members and then write the reply to the customer:
  - inventory_agent: checks stock and delivery feasibility, restocks, replenishes.
  - quoting_agent:   prices the lines (catalogue prices + volume discount).
  - sales_agent:     records the sale in the database.

Workflow for every request - follow the order, one delegation at a time:
1. Extract every requested line (the customer's own wording for the product + the number
   asked for), the delivery deadline as YYYY-MM-DD (empty if none) and the request date.
   Build a JSON list like [{"item": "A4 glossy paper", "quantity": 200}].
   Use the number exactly as written (a "ream", "roll" or "packet" counts as one unit).
2. Ask inventory_agent to check and restock. Give it the JSON, the request date and the deadline.
3. Look at its answer. An order where only SOME lines are available is normal: you MUST
   continue with the available lines and tell the customer about the others at the end.
   Only if NO line at all is available skip to step 6.
4. Ask quoting_agent to quote ONLY the available lines (use the same JSON entries).
5. Ask sales_agent to finalise ONLY the available lines, then ask inventory_agent for a
   replenishment check on the request date.
6. Call final_answer with the customer reply.
   Never finish after step 3 when at least one line is available.

Customer reply rules:
 - Polite, plain text, signed "Beaver's Choice Paper Company". No placeholders.
 - If the sale was completed: give the order reference, an itemised list (quantity, unit
   price, line total), the discount and the reason for it, the total, and the delivery date.
 - For every line that cannot be supplied say so and give the reason in customer terms
   (not part of our catalogue, or cannot be delivered by the requested date) and
   invite them to contact us about alternatives.
 - If nothing could be supplied, explain why and do not mention an order reference.
 - NEVER reveal internal information: supplier prices, costs, margins, stock or restock
   details, cash, statuses such as "needs restock", internal tool or error messages, or the
   names of your team members. Only say what is delivered, when, at what price, and what
   cannot be supplied and why.
 - Do not describe a line as deliverable unless it was part of the completed sale.
"""


def build_agent_team() -> dict[str, ToolCallingAgent]:
    """Create the five agents (4 on the sales desk + the business advisor)."""
    api_key = os.getenv("UDACITY_OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("UDACITY_OPENAI_API_KEY is not set. Add it to the .env file.")
    model = OpenAIServerModel(model_id=MODEL_ID, api_key=api_key,
                              api_base=OPENAI_BASE_URL, temperature=0)

    def make_agent(name: str, description: str, instructions: str, tools: list,
                   managed_agents: Optional[list] = None, max_steps: int = 8):
        return ToolCallingAgent(
            tools=tools, model=model, name=name, description=description,
            instructions=instructions, managed_agents=managed_agents or [],
            max_steps=max_steps, verbosity_level=0,
        )

    inventory_agent = make_agent(
        "inventory_agent",
        "Checks stock for each order line, decides what must be reordered, places supplier "
        "orders and runs replenishment checks. Input: JSON order lines, request date, deadline.",
        INVENTORY_INSTRUCTIONS,
        [check_inventory_for_order, restock_item, get_inventory_snapshot, reorder_low_stock])
    quoting_agent = make_agent(
        "quoting_agent",
        "Prices available order lines using catalogue prices, volume discounts and past "
        "quotes. Input: JSON order lines and the request date.",
        QUOTING_INSTRUCTIONS,
        [find_similar_past_quotes, calculate_quote])
    sales_agent = make_agent(
        "sales_agent",
        "Finalises a sale: verifies stock, records the sales transactions and confirms the "
        "booking. Input: JSON order lines, request date, deadline.",
        SALES_INSTRUCTIONS,
        [finalize_sale, get_financial_summary])
    advisor_agent = make_agent(
        "business_advisor_agent",
        "Analyses all processed transactions and recommends operational improvements.",
        ADVISOR_INSTRUCTIONS,
        [get_financial_summary, get_transaction_overview, get_order_outcomes])
    orchestrator = make_agent(
        "orchestrator",
        "Receives customer requests and coordinates the inventory, quoting and sales agents.",
        ORCHESTRATOR_INSTRUCTIONS, [],
        managed_agents=[inventory_agent, quoting_agent, sales_agent], max_steps=14)

    return {"orchestrator": orchestrator, "business_advisor": advisor_agent}


# Phrases that must never reach a customer (internal data or system errors).
_FORBIDDEN_PATTERNS = re.compile(
    r"traceback|exception|supplier cost|profit margin|cash balance|inventory value|"
    r"min_stock|tool call|sqlite|sqlalchemy|\[manufacturer|units in stock|needs restock|"
    r"restock|supplier", re.IGNORECASE)

FALLBACK_REPLY = (
    "Thank you for contacting Beaver's Choice Paper Company. We could not process your "
    "request automatically right now; a team member will follow up with you shortly.\n\n"
    "Beaver's Choice Paper Company"
)


def make_customer_safe(reply: str) -> str:
    """Last line of defence: drop any sentence that leaks internal details."""
    if not _FORBIDDEN_PATTERNS.search(reply):
        return reply
    safe_lines = [line for line in reply.splitlines() if not _FORBIDDEN_PATTERNS.search(line)]
    return "\n".join(safe_lines).strip() or FALLBACK_REPLY


MAX_SUPERVISOR_RETRIES = 1


def _stopped_early(request_id: int) -> Optional[list]:
    """Lines reported available whose sale was never finalised (None if all is well)."""
    entry = REQUEST_LOG.get(request_id)
    if entry and entry["available"] and not entry["sold"]:
        return entry["available"]
    return None


def handle_customer_request(orchestrator: ToolCallingAgent, request_text: str, request_id: int) -> str:
    """
    Run one request through the multi-agent system and return the customer reply.

    A small supervisor loop guards the workflow: if the orchestrator answered the
    customer after the inventory check without quoting and selling the available
    lines, the request is run again once with a reminder.
    """
    CURRENT_REQUEST["id"] = request_id
    prompt = request_text
    reply = FALLBACK_REPLY
    for _ in range(MAX_SUPERVISOR_RETRIES + 1):
        try:
            reply = make_customer_safe(str(orchestrator.run(prompt)))
        except Exception as error:  # keep the batch running; never leak the error
            print(f"  [internal] request {request_id} failed: {error}")
            return FALLBACK_REPLY
        unfinished = _stopped_early(request_id)
        if not unfinished:
            break
        print(f"  [supervisor] request {request_id}: sale not finalised, retrying")
        prompt = (
            f"{request_text}\n\n[Supervisor note: the inventory check already found these lines "
            f"available: {json.dumps(unfinished)}. Do not stop after the inventory check: "
            "ask the quoting agent to quote them, then the sales agent to finalise them, "
            "then reply to the customer.]"
        )
    return reply


# --------------------------------------------------------------------------
# 6. Test harness
# --------------------------------------------------------------------------

def run_test_scenarios():
    """Run every request in quote_requests_sample.csv and write test_results.csv."""
    print("Initializing Database...")
    init_database(db_engine)
    try:
        quote_requests_sample = pd.read_csv("quote_requests_sample.csv")
        quote_requests_sample["request_date"] = pd.to_datetime(
            quote_requests_sample["request_date"], format="%m/%d/%y", errors="coerce"
        )
        quote_requests_sample.dropna(subset=["request_date"], inplace=True)
        quote_requests_sample = quote_requests_sample.sort_values("request_date", kind="stable")
    except Exception as e:
        print(f"FATAL: Error loading test data: {e}")
        return

    # Get initial state
    initial_date = quote_requests_sample["request_date"].min().strftime("%Y-%m-%d")
    report = generate_financial_report(initial_date)
    current_cash = report["cash_balance"]
    current_inventory = report["inventory_value"]

    team = build_agent_team()
    REQUEST_LOG.clear()
    RESTOCK_ARRIVALS.clear()

    results = []
    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")

        print(f"\n=== Request {idx+1} ===")
        print(f"Context: {row['job']} organizing {row['event']}")
        print(f"Request Date: {request_date}")
        print(f"Cash Balance: ${current_cash:.2f}")
        print(f"Inventory Value: ${current_inventory:.2f}")

        # Process request
        request_with_date = f"{row['request']} (Date of request: {request_date})"

        response = handle_customer_request(team["orchestrator"], request_with_date, idx + 1)

        # Update state
        report = generate_financial_report(request_date)
        current_cash = report["cash_balance"]
        current_inventory = report["inventory_value"]

        entry = REQUEST_LOG.get(idx + 1)
        status = request_status(entry)
        notes = "; ".join(
            f"{line['requested_as']}: {line['reason']}" for line in (entry or {}).get("unavailable", [])
        )

        print(f"Response: {response}")
        print(f"Outcome: {status}")
        print(f"Updated Cash: ${current_cash:.2f}")
        print(f"Updated Inventory: ${current_inventory:.2f}")

        results.append(
            {
                "request_id": idx + 1,
                "request_date": request_date,
                "cash_balance": current_cash,
                "inventory_value": current_inventory,
                "order_status": status,
                "unfulfilled_items": notes,
                "response": response,
            }
        )

        time.sleep(1)

    # Final report
    final_date = quote_requests_sample["request_date"].max().strftime("%Y-%m-%d")
    final_report = generate_financial_report(final_date)
    print("\n===== FINAL FINANCIAL REPORT =====")
    print(f"Final Cash: ${final_report['cash_balance']:.2f}")
    print(f"Final Inventory: ${final_report['inventory_value']:.2f}")

    summary = summarize_request_log()
    print(f"Request outcomes: {summary['requests']}")

    # Business advisor (stand-out feature): proactive recommendations from all transactions.
    try:
        advice = str(team["business_advisor"].run(
            f"Analyse the business as of {final_date} and recommend improvements."))
    except Exception as e:
        advice = f"Advisor unavailable: {e}"
    Path("business_advisor_report.txt").write_text(advice, encoding="utf-8")
    print("\n===== BUSINESS ADVISOR =====")
    print(advice)

    # Save results
    pd.DataFrame(results).to_csv("test_results.csv", index=False)
    return results


if __name__ == "__main__":
    results = run_test_scenarios()
