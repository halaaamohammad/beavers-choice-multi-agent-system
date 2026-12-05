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
from dataclasses import dataclass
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

# Units. The catalogue prices paper by the sheet, so a customer's "ream" is converted
# openly (and shown to the customer) using the standard ream size.
SHEETS_PER_REAM = 500
SHEET_CATEGORIES = {"paper", "specialty"}

# Bookkeeping shared by the tools and the test harness.
# RESTOCK_ARRIVALS: item_name -> date the latest supplier delivery reaches our warehouse.
# CURRENT_REQUEST:  id of the request being handled (its ledger is in ORDERS, section 2b).
RESTOCK_ARRIVALS: dict[str, str] = {}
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
    "width", "biodegradable", "per", "heavy", "variou",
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
# 2b. Reading the request and the order ledger
# --------------------------------------------------------------------------
# Every line of the customer's message is read by code (not by an LLM) into an
# OrderLine that keeps the ORIGINAL wording, quantity and unit next to the
# normalised catalogue item, quantity, price and execution status. The tools update
# these records, so the reply that reaches the customer can be checked against what
# was really executed (section 2c) instead of against what an LLM remembers.

@dataclass
class OrderLine:
    """One thing the customer asked for, from the request to the final outcome."""
    line_no: int
    original_text: str                  # e.g. '500 reams of printer paper'
    description: str                    # e.g. 'printer paper'
    original_quantity: int              # 500
    original_unit: Optional[str] = None  # 'ream' (None when the customer gave no unit)
    # Filled in by the inventory check:
    item_name: Optional[str] = None     # exact catalogue name
    units_requested: Optional[int] = None  # quantity in catalogue units (sheets, rolls, ...)
    conversion_note: str = ""           # '500 reams = 250,000 sheets (500 sheets per ream)'
    substitution_note: str = ""         # set when the catalogue item is only a close match
    status: str = "pending"             # pending|available|needs_restock|sold|declined|needs_clarification
    reason: str = ""                    # customer-friendly reason for a declined line
    reorder_quantity: int = 0
    expected_delivery_date: Optional[str] = None
    # Filled in by the sale:
    unit_price: Optional[float] = None
    list_total: Optional[float] = None  # units x unit price, before discount
    line_total: Optional[float] = None  # after the volume discount

    def decline(self, reason: str, status: str = "declined") -> None:
        self.status, self.reason = status, reason


@dataclass
class OrderRecord:
    """The ledger for one customer request: every line plus the sale it produced."""
    request_id: int
    request_text: str
    request_date: str
    delivery_deadline: Optional[str]
    lines: list[OrderLine]
    order_reference: Optional[str] = None
    discount_rate: float = 0.0
    subtotal: float = 0.0
    discount_amount: float = 0.0
    total: float = 0.0
    pricing_explanation: str = ""
    delivery_date: Optional[str] = None
    completed_by: str = "agents"        # "agents" or "safety_net" (see handle_customer_request)
    reply_source: str = ""              # "agents", "agents_after_feedback" or "order_records"

    def lines_with(self, *statuses: str) -> list[OrderLine]:
        return [line for line in self.lines if line.status in statuses]


# Registry of ledgers, one per request id (also read by the business advisor).
ORDERS: dict[int, OrderRecord] = {}


def _active_order() -> OrderRecord:
    """The ledger of the request being handled right now (tools never take quantities)."""
    order = ORDERS.get(CURRENT_REQUEST["id"])
    if order is None:
        raise RuntimeError("There is no customer request being handled.")
    return order


# --- reading the customer's message -----------------------------------------

_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
          r"sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DATE_IN_TEXT = re.compile(rf"\b{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s*\d{{4}})?\b",
                           re.IGNORECASE)

# Things that contain numbers but are not quantities: dates, sizes (8.5"x11"), percentages.
_NOT_A_QUANTITY = [
    _DATE_IN_TEXT,
    re.compile(r"\d{4}-\d{2}-\d{2}"),
    re.compile(r"\d+(?:\.\d+)?\s*\"?\s*x\s*\d+(?:\.\d+)?\s*\"?", re.IGNORECASE),
    re.compile(r"\d+(?:\.\d+)?\s*%"),
]

# "<number> [unit [of]] <description>" up to the start of the next item or the end of
# the sentence.
_ORDER_LINE_PATTERN = re.compile(
    r"""
    (?<![\w.,$])(?P<qty>\d{1,3}(?:,\d{3})+|\d+)(?![\w.,]*\d)      # the quantity
    \s+
    (?:(?P<unit>sheets?|reams?|rolls?|packets?|packs?|packages?|boxes|box|cartons?)\b
       \s*(?:of\s+)?)?                                            # optional selling unit
    (?P<desc>[^\n;]+?)                                            # the product wording
    (?=   \s*,?\s*(?:and\s+|along\s+with\s+|plus\s+)?(?<![\w.,$])\d   # next quantity
        | \s+for\s | \s+(?:to\s+be\s+)?deliver | \s+by\s | \s+needed
        | \s+(?:we|i)\s | [.;]\s | \.$ | \n | $ )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _extract_deadline(text: str, request_date: str) -> Optional[str]:
    """First calendar date written in the message (e.g. 'April 15, 2025'), as YYYY-MM-DD."""
    match = _DATE_IN_TEXT.search(text)
    if not match:
        return None
    cleaned = re.sub(r"(?<=\d)(st|nd|rd|th)", "", match.group(0))
    if not re.search(r"\d{4}", cleaned):
        cleaned += f" {request_date[:4]}"
    parsed = pd.to_datetime(cleaned, errors="coerce")
    return None if pd.isna(parsed) else parsed.strftime("%Y-%m-%d")


def parse_customer_request(request_text: str, request_id: int, request_date: str) -> OrderRecord:
    """
    Read the customer's message into an OrderRecord that keeps every requested line
    with its original wording, quantity and unit.
    """
    masked = request_text
    for pattern in _NOT_A_QUANTITY:
        masked = pattern.sub(lambda m: "_" * len(m.group(0)), masked)

    lines: list[OrderLine] = []
    for match in _ORDER_LINE_PATTERN.finditer(masked):
        description = request_text[match.start("desc"):match.end("desc")].strip(" \t,.:;")
        original_text = request_text[match.start():match.end("desc")].strip(" \t,.:;")
        unit = match.group("unit")
        if unit:
            unit = "box" if unit.lower().startswith("box") else unit.lower().rstrip("s")
        lines.append(OrderLine(
            line_no=len(lines) + 1,
            original_text=re.sub(r"\s+", " ", original_text),
            description=description,
            original_quantity=int(match.group("qty").replace(",", "")),
            original_unit=unit,
        ))
    return OrderRecord(
        request_id=request_id, request_text=request_text, request_date=request_date,
        delivery_deadline=_extract_deadline(request_text, request_date), lines=lines)


# --- units -------------------------------------------------------------------

_ROLL_ITEMS = {"Party streamers", "Decorative adhesive tape (washi tape)",
               "Rolls of banner paper (36-inch width)"}


def _selling_unit(item_name: str) -> str:
    """The unit the catalogue price refers to (sheet, roll or single unit)."""
    if item_name in _ROLL_ITEMS:
        return "roll"
    return "sheet" if CATALOG[item_name]["category"] in SHEET_CATEGORIES else "unit"


def _quantity_text(units: int, item_name: str) -> str:
    unit = _selling_unit(item_name)
    return f"{units:,} {unit}{'' if units == 1 else 's'}"


def _convert_to_catalog_units(line: OrderLine, item_name: str) -> tuple[Optional[int], str, str]:
    """
    Turn the customer's quantity and unit into catalogue units.

    Returns (units, conversion_note, clarification). A known pack size (a ream is
    500 sheets) is converted openly; an unknown one is NOT guessed - the customer is
    asked instead.
    """
    unit, quantity = line.original_unit, line.original_quantity
    selling = _selling_unit(item_name)
    if unit is None or unit == selling:
        return quantity, "", ""
    if unit == "ream" and selling == "sheet":
        sheets = quantity * SHEETS_PER_REAM
        return sheets, (f"{quantity:,} {'ream' if quantity == 1 else 'reams'} = {sheets:,} sheets "
                        f"({SHEETS_PER_REAM} sheets per ream)"), ""
    return None, "", (
        f"We sell {item_name.lower()} by the single {selling}, and we do not know how many come "
        f"in a {unit}. Please tell us how many individual {selling}s you need and we will quote it.")


def _substitution_note(description: str, item_name: str) -> str:
    """Say so when the catalogue item is only a close match for the customer's wording."""
    lowered = description.lower()
    if any(re.search(pattern, lowered) for pattern, _ in _PHRASE_SYNONYMS):
        return ""   # an explicit, deliberate mapping (e.g. poster boards -> large poster paper)
    own_tokens = set(_CATALOG_TOKENS[item_name])
    unmatched = [t for t in dict.fromkeys(_normalize_tokens(description))
                 if t not in own_tokens and t not in _GENERIC_TOKENS and t != "colored"]
    if not unmatched:
        return ""
    return (f"closest catalogue item; we do not stock a separate "
            f"'{' '.join(unmatched)}' variant")


def _not_offered_reason(line: OrderLine) -> str:
    size = re.search(r"\b(a[0-6])\b", line.description, re.IGNORECASE)
    if size and size.group(1).lower() in UNSUPPORTED_SIZES:
        return (f"We do not stock {size.group(1).upper()} paper; our paper sizes are A4 "
                "and letter size.")
    return "This product is not part of our catalogue."


# --------------------------------------------------------------------------
# 2c. Customer reply: rendering from the ledger and validation against it
# --------------------------------------------------------------------------

def _money(value: float) -> str:
    return f"${value:,.2f}"


def _pretty_date(iso_date: str) -> str:
    parsed = datetime.strptime(iso_date, "%Y-%m-%d")
    return f"{parsed.strftime('%B')} {parsed.day}, {parsed.year}"


def _delivery_text(order: OrderRecord) -> str:
    """Delivery promise: by the customer's deadline, or on the ready date if none was given."""
    if order.delivery_deadline:
        return f"by {_pretty_date(order.delivery_deadline)}"
    return f"on {_pretty_date(order.delivery_date or order.request_date)}"


def render_order_summary(order: OrderRecord) -> str:
    """
    The itemised outcome for EVERY line the customer asked for, built only from
    recorded results: original wording, what was confirmed (item, quantity, unit
    price, line amount) or why not, then subtotal, discount and total.
    """
    sold = order.lines_with("sold")
    unsold = order.lines_with("declined", "needs_clarification")
    out: list[str] = []

    if sold:
        out += [f"Order reference: {order.order_reference}",
                f"Delivery: {_delivery_text(order)}", "", "Items we confirm:"]
        for line in sold:
            quantity = line.conversion_note or _quantity_text(line.units_requested, line.item_name)
            out.append(f"{line.line_no}. You asked for: {line.original_text}")
            out.append(f"   We confirm: {line.item_name} - {quantity} x {_money(line.unit_price)} "
                       f"per {_selling_unit(line.item_name)} = {_money(line.list_total)}")
            if line.substitution_note:
                out.append(f"   Note: {line.substitution_note}.")
        out.append("")
        out.append(f"Subtotal: {_money(order.subtotal)}")
        if order.discount_rate:
            out.append(f"Volume discount ({round(order.discount_rate * 100)}%): "
                       f"-{_money(order.discount_amount)}")
        out.append(f"Total: {_money(order.total)}")
        out.append(order.pricing_explanation)

    if unsold:
        if out:
            out.append("")
        out.append("Items we cannot supply:")
        for line in unsold:
            out.append(f"{line.line_no}. You asked for: {line.original_text}")
            out.append(f"   Not supplied: {line.reason}")
    return "\n".join(out)


NO_LINES_REPLY = (
    "Dear Customer,\n\nThank you for contacting Beaver's Choice Paper Company. We could not "
    "find a list of items with quantities in your message. Please send us each product and "
    "the number you need (for example \"500 sheets of A4 paper\") and the date you need them "
    "by, and we will quote it straight away.\n\nBest regards,\nBeaver's Choice Paper Company"
)


def render_customer_reply(order: OrderRecord) -> str:
    """A complete customer reply written from the ledger alone (used when the agents' own
    reply fails the checks in validate_customer_reply)."""
    if not order.lines:
        return NO_LINES_REPLY
    sold = bool(order.lines_with("sold"))
    unsold = order.lines_with("declined", "needs_clarification")
    if sold and unsold:
        closing = ("Only part of your request can be supplied; the reason for each remaining "
                   "item is shown above. Please contact us if you would like to discuss "
                   "alternatives for those items.")
    elif sold:
        closing = "Thank you for choosing Beaver's Choice Paper Company."
    else:
        closing = ("We are sorry that we cannot supply this request as asked. The reason for "
                   "each item is shown above. Please contact us and we will be happy to "
                   "suggest alternatives.")
    return ("Dear Customer,\n\nThank you for your request. Here is the outcome for each item "
            f"you asked for.\n\n{render_order_summary(order)}\n\n{closing}\n\n"
            "Best regards,\nBeaver's Choice Paper Company")


def _numbers_match(value: float, allowed: set[float]) -> bool:
    return any(abs(value - a) < 0.005 for a in allowed)


def _squash(text: str) -> str:
    """Compare wording ignoring case, markdown emphasis and runs of whitespace."""
    return re.sub(r"\s+", " ", text.replace("*", "")).strip().lower()


def validate_customer_reply(reply: str, order: OrderRecord) -> list[str]:
    """
    Check a customer reply against what was actually executed. Returns a list of
    problems (empty list = the reply is faithful to the ledger):

      * every requested line is restated with the customer's own wording and quantity,
        followed by its recorded outcome (confirmed with its amount, or declined with
        the recorded reason), and any unit conversion or close-match note is shown;
      * the order reference appears if, and only if, something was sold;
      * every dollar amount shown is a recorded price, line amount, subtotal,
        discount or total - nothing invented, and the total is stated;
      * every quantity shown next to a unit is a quantity from the request or its
        stated conversion; every percentage is the recorded discount rate.

    Privacy (no costs, margins, stock or error text) is enforced separately by
    make_customer_safe.
    """
    problems: list[str] = []
    sold = order.lines_with("sold")

    # 1. Order reference
    if sold and order.order_reference not in reply:
        problems.append(f"the order reference {order.order_reference} is missing")
    if not sold and re.search(r"\bBC-\d", reply):
        problems.append("an order reference is shown although nothing was sold")

    # 2. Every original line is restated as the customer wrote it, with its recorded outcome
    squashed = _squash(reply)
    for line in order.lines:
        label = f"line {line.line_no} ('{line.original_text}')"
        if _squash(line.original_text) not in squashed:
            problems.append(f"{label} is not restated with its original wording and quantity")
        elif line.status in ("declined", "needs_clarification"):
            if _squash(line.reason) not in squashed:
                problems.append(f"{label} does not give the recorded reason: \"{line.reason}\"")
        elif line.status == "sold":
            if line.conversion_note and _squash(line.conversion_note) not in squashed:
                problems.append(f"{label} does not show the unit conversion: {line.conversion_note}")
            if line.substitution_note and _squash(line.substitution_note) not in squashed:
                problems.append(f"{label} does not mention that it is a {line.substitution_note}")
            if f"{line.list_total:,.2f}" not in reply and f"{line.line_total:,.2f}" not in reply:
                problems.append(f"{label} does not show its amount")

    # 3. Money reconciles with the records
    allowed_money: set[float] = set()
    for line in sold:
        allowed_money |= {line.unit_price, line.list_total, line.line_total}
    if sold:
        allowed_money |= {order.subtotal, order.discount_amount, order.total}
    shown_money = [float(m.replace(",", "")) for m in re.findall(r"\$\s?(\d[\d,]*(?:\.\d+)?)", reply)]
    for value in shown_money:
        if not _numbers_match(value, allowed_money):
            problems.append(f"the amount ${value:,.2f} does not match any recorded price")
    if sold and not _numbers_match(order.total, set(shown_money)):
        problems.append(f"the total {_money(order.total)} is not stated")

    # 4. Quantities next to a unit come from the request (or its stated conversion)
    allowed_quantities = {1, SHEETS_PER_REAM} | {tier for tier, _ in VOLUME_DISCOUNT_TIERS}
    for line in order.lines:
        allowed_quantities |= {line.original_quantity, line.units_requested} - {None}
    allowed_quantities.add(sum(line.units_requested for line in sold))
    for text in re.findall(r"(\d[\d,]*)\s+(?:sheets?|reams?|rolls?|units?|pieces?|packets?|packs?|boxes|cartons?)\b",
                           reply, flags=re.IGNORECASE):
        if int(text.replace(",", "")) not in allowed_quantities:
            problems.append(f"the quantity {text} does not match the request or the order")

    # 5. Percentages are the recorded discount (or part of the customer's own wording)
    allowed_percent = {round(order.discount_rate * 100)} if sold else set()
    allowed_percent |= {float(p) for p in re.findall(r"(\d+(?:\.\d+)?)\s*%", order.request_text)}
    for percent in re.findall(r"(\d+(?:\.\d+)?)\s*%", reply):
        if float(percent) not in allowed_percent:
            problems.append(f"the percentage {percent}% does not match the recorded discount")
    return problems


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
    Price (item_name, units) pairs with the volume discount.

    Returns the priced lines, discount rate, subtotal, discount amount, total and a
    customer-friendly explanation. This is the single source of truth for prices: the
    quote and the final sale both call it, so the customer is always charged what was
    quoted, and subtotal - discount_amount == total exactly.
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
    subtotal = round(sum(line["line_total_before_discount"] for line in priced), 2)
    total = round(sum(line["line_total"] for line in priced), 2)
    if rate:
        explanation = (f"A {round(rate * 100)}% volume discount applies because your order "
                       f"covers {total_units:,} units in total.")
    else:
        explanation = (f"No volume discount applies: discounts start at "
                       f"{VOLUME_DISCOUNT_TIERS[-1][0]} units in total and your order covers "
                       f"{total_units:,} units.")
    return {"lines": priced, "discount_rate": rate, "subtotal": subtotal,
            "discount_amount": round(subtotal - total, 2), "total": total,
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


# --------------------------------------------------------------------------
# 3b. Order processing on the ledger (used by the tools and by the safety net)
# --------------------------------------------------------------------------

def _late_reason(deadline: str) -> str:
    return f"We could not deliver this item by {_pretty_date(deadline)}."


UNAVAILABLE_REASON = "This item is not available in the quantity requested."


def _check_order(order: OrderRecord) -> None:
    """
    Decide for every pending line whether it can be supplied by the deadline.
    Each line ends as "available", "needs_restock" or "declined" with a reason.
    Nothing is bought here. Uses get_cash_balance, get_stock_level (via
    _current_stock) and get_supplier_delivery_date.
    """
    date, deadline = order.request_date, order.delivery_deadline
    cash = get_cash_balance(date)
    committed_cost = 0.0
    reserved: dict[str, int] = {}   # units already promised to earlier lines of this order

    for line in order.lines_with("pending"):
        item_name = resolve_catalog_item(line.description)
        if item_name is None:
            line.decline(_not_offered_reason(line))
            continue
        line.item_name = item_name
        line.substitution_note = _substitution_note(line.description, item_name)

        units, conversion_note, clarification = _convert_to_catalog_units(line, item_name)
        if clarification:
            line.decline(clarification, status="needs_clarification")
            continue
        line.units_requested, line.conversion_note = units, conversion_note

        stock = _current_stock(item_name, date) - reserved.get(item_name, 0)
        if stock >= units:
            arrival = max(date, RESTOCK_ARRIVALS.get(item_name, date))
            if deadline and arrival > deadline:
                line.decline(_late_reason(deadline))
                continue
            reserved[item_name] = reserved.get(item_name, 0) + units
            line.status, line.expected_delivery_date = "available", arrival
            continue

        # Not enough on hand: order the shortfall plus safety stock, or the bare
        # shortfall if the larger order would arrive after the deadline.
        shortfall = units - stock
        for reorder_quantity in (shortfall + _min_stock_level(item_name), shortfall):
            arrival = get_supplier_delivery_date(date, reorder_quantity)
            if deadline is None or arrival <= deadline:
                break
        else:
            line.decline(_late_reason(deadline))
            continue

        cost = round(reorder_quantity * CATALOG[item_name]["unit_price"] * SUPPLIER_COST_RATIO, 2)
        if committed_cost + cost > cash - MIN_CASH_RESERVE:
            line.decline(UNAVAILABLE_REASON)
            continue
        committed_cost += cost
        reserved[item_name] = reserved.get(item_name, 0) + units
        line.status, line.reorder_quantity, line.expected_delivery_date = (
            "needs_restock", reorder_quantity, arrival)


def _restock_line(order: OrderRecord, line: OrderLine) -> dict:
    """Place the supplier order for one "needs_restock" line; the line then becomes available."""
    result = _place_restock_order(line.item_name, line.reorder_quantity, order.request_date)
    if result["status"] == "ordered":
        line.status, line.expected_delivery_date = "available", result["expected_delivery_date"]
    else:
        line.decline(UNAVAILABLE_REASON)
    return result


def _complete_sale(order: OrderRecord) -> None:
    """
    Sell every available line: re-verify stock, price the order once with the volume
    discount, write one 'sales' transaction per line and issue the order reference.
    Idempotent: an order that already has a reference is never sold twice.
    """
    if order.order_reference:
        return
    date, deadline = order.request_date, order.delivery_deadline

    reserved: dict[str, int] = {}
    sellable: list[OrderLine] = []
    for line in order.lines_with("available"):
        if _current_stock(line.item_name, date) - reserved.get(line.item_name, 0) < line.units_requested:
            line.decline(UNAVAILABLE_REASON)
        elif deadline and (line.expected_delivery_date or date) > deadline:
            line.decline(_late_reason(deadline))
        else:
            reserved[line.item_name] = reserved.get(line.item_name, 0) + line.units_requested
            sellable.append(line)
    if not sellable:
        return

    priced = _price_lines([(line.item_name, line.units_requested) for line in sellable])
    for line, price in zip(sellable, priced["lines"]):
        line.unit_price = price["unit_price"]
        line.list_total = price["line_total_before_discount"]
        line.line_total = price["line_total"]
        create_transaction(line.item_name, "sales", line.units_requested, line.line_total, date)
        line.status = "sold"

    # Unique per request. (The starter's transaction id is not used: it comes from
    # last_insert_rowid() on a different connection and can repeat.)
    order.order_reference = f"BC-{date.replace('-', '')}-{order.request_id:03d}"
    order.discount_rate = priced["discount_rate"]
    order.subtotal = priced["subtotal"]
    order.discount_amount = priced["discount_amount"]
    order.total = priced["total"]
    order.pricing_explanation = priced["pricing_explanation"]
    order.delivery_date = max(line.expected_delivery_date or date for line in sellable)


def _ensure_order_processed(order: OrderRecord) -> bool:
    """
    Safety net used after the agents have finished: carry any unfinished step through
    with the same functions the tools call. Returns True if it had to act.
    """
    acted = False
    if order.lines_with("pending"):
        _check_order(order)
        acted = True
    for line in order.lines_with("needs_restock"):
        _restock_line(order, line)
        acted = True
    if order.lines_with("available"):
        _complete_sale(order)
        acted = True
    if acted:
        order.completed_by = "safety_net"
    return acted


# --------------------------------------------------------------------------
# 4a. Tools for the INVENTORY agent
# --------------------------------------------------------------------------

@tool
def check_inventory_for_order() -> dict:
    """
    Check, line by line, whether the customer's current order can be supplied by the
    delivery deadline. This is read-only: it does not buy anything. The order lines
    were recorded by the system from the customer's message, so no arguments are needed.

    Each line gets one status: "available" (can be supplied), "needs_restock" (can be
    supplied once restock_item has been called for that line_number) or "declined"
    (cannot be supplied; the reason is written for the customer).

    Returns:
        A dict with the delivery deadline and one entry per line (line_no, you_asked_for,
        catalogue_item, status, reason, expected_delivery_date). If no line can be
        supplied it also contains customer_summary, the finished text for the customer.
    """
    order = _active_order()
    _check_order(order)
    report = []
    for line in order.lines:
        entry = {"line_no": line.line_no, "you_asked_for": line.original_text,
                 "status": {"declined": "declined", "needs_clarification": "declined",
                            "sold": "available"}.get(line.status, line.status)}
        if line.item_name:
            entry["catalogue_item"] = line.item_name
        if line.reason:
            entry["reason"] = line.reason
        if line.expected_delivery_date:
            entry["expected_delivery_date"] = line.expected_delivery_date
        report.append(entry)
    result = {"delivery_deadline": order.delivery_deadline, "lines": report}
    if not order.lines_with("available", "needs_restock", "sold"):
        result["customer_summary"] = render_order_summary(order)
    return result


@tool
def restock_item(line_number: int) -> dict:
    """
    Place a supplier order (stock_orders transaction) so that one order line can be
    supplied. Call it only for lines that check_inventory_for_order marked "needs_restock".
    The quantity to order is decided by the system from the order record.

    Args:
        line_number: The line_no of the order line to restock, as listed by check_inventory_for_order.

    Returns:
        A dict with the new status of the line ("available" or "declined"), its reason if
        declined, and the expected delivery date.
    """
    order = _active_order()
    line = next((l for l in order.lines if l.line_no == int(line_number)), None)
    if line is None or line.status != "needs_restock":
        return {"line_no": line_number, "status": line.status if line else "unknown_line",
                "message": "Nothing to restock for this line."}
    _restock_line(order, line)
    result = {"line_no": line.line_no, "status": "available" if line.status == "available" else "declined"}
    if line.reason:
        result["reason"] = line.reason
    if line.expected_delivery_date:
        result["expected_delivery_date"] = line.expected_delivery_date
    return result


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

    While a customer request is being handled the check is always dated on that
    request's date (taken from the order record, not from the argument), so supplier
    orders are never booked on a delivery deadline or any other date.

    Args:
        as_of_date: Date of the check, YYYY-MM-DD (used only outside a customer request).

    Returns:
        A dict listing the supplier orders that were placed and those skipped.
    """
    active = ORDERS.get(CURRENT_REQUEST["id"])
    date = active.request_date if active else _to_iso_date(as_of_date)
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
def calculate_quote() -> dict:
    """
    Price the available lines of the customer's current order with catalogue prices and
    the volume discount. This is a preview: nothing is booked. The lines come from the
    order record, so no arguments are needed.

    Returns:
        A dict with the priced lines (line_no, you_asked_for, catalogue_item, units,
        unit_price, line_total_before_discount), subtotal, discount_rate, discount_amount,
        total and a customer-friendly pricing_explanation.
    """
    order = _active_order()
    lines = order.lines_with("available")
    if not lines:
        return {"status": "nothing_to_quote",
                "message": "No line of this order is available to be quoted."}
    priced = _price_lines([(line.item_name, line.units_requested) for line in lines])
    return {
        "status": "quoted",
        "lines": [{"line_no": line.line_no, "you_asked_for": line.original_text,
                   "catalogue_item": line.item_name, "units": line.units_requested,
                   "unit_price": price["unit_price"],
                   "line_total_before_discount": price["line_total_before_discount"]}
                  for line, price in zip(lines, priced["lines"])],
        "subtotal": priced["subtotal"], "discount_rate": priced["discount_rate"],
        "discount_amount": priced["discount_amount"], "total": priced["total"],
        "pricing_explanation": priced["pricing_explanation"],
    }


# --------------------------------------------------------------------------
# 4c. Tools for the SALES agent (also used by the business advisor)
# --------------------------------------------------------------------------

@tool
def finalize_sale() -> dict:
    """
    Complete the sale of the customer's current order: re-verify stock for each
    available line, price the order and record one 'sales' transaction per line (this is
    what changes the cash balance). Calling it twice never sells twice.
    The lines come from the order record, so no arguments are needed.

    Returns:
        A dict with status "completed" or "nothing_sold", the order_reference, the
        total_charged and customer_summary: the finished, itemised text for the customer
        covering every line of the request (confirmed lines with prices, and declined
        lines with reasons).
    """
    order = _active_order()
    waiting = order.lines_with("pending", "needs_restock")
    if waiting:
        return {"status": "not_ready",
                "message": f"Lines {[l.line_no for l in waiting]} still need the inventory check "
                           "or restock step before the sale can be finalised."}
    _complete_sale(order)
    return {
        "status": "completed" if order.order_reference else "nothing_sold",
        "order_reference": order.order_reference,
        "total_charged": order.total,
        "customer_summary": render_order_summary(order),
    }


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


def request_status(order: Optional[OrderRecord]) -> str:
    """Classify an order as fulfilled / partially_fulfilled / not_fulfilled."""
    if order is None or not order.lines_with("sold"):
        return "not_fulfilled"
    return "fulfilled" if all(line.status == "sold" for line in order.lines) else "partially_fulfilled"


def summarize_request_log() -> dict:
    """Aggregate the order ledgers into outcome counts (used by a tool and the harness)."""
    outcomes = {"fulfilled": 0, "partially_fulfilled": 0, "not_fulfilled": 0}
    reasons: dict[str, int] = {}
    revenue = 0.0
    for order in ORDERS.values():
        outcomes[request_status(order)] += 1
        revenue += order.total
        for line in order.lines_with("declined", "needs_clarification"):
            reasons[line.reason] = reasons.get(line.reason, 0) + 1
    return {"requests": outcomes, "unavailable_reasons": reasons, "revenue": round(revenue, 2)}


# --------------------------------------------------------------------------
# 5. Agents and orchestration
# --------------------------------------------------------------------------

INVENTORY_INSTRUCTIONS = """
You are the Inventory Agent of Beaver's Choice Paper Company. You own stock levels and
supplier orders - nothing else (no prices, no sales).
The customer's order lines are already recorded by the system and your tools work on the
order being handled, so you never type item names or quantities.

When asked to check an order:
1. Call check_inventory_for_order ONCE.
2. For every line whose status is "needs_restock", call restock_item with that line_no.
   Never restock other lines.
3. Report back to the manager for EVERY line: its line_no, you_asked_for (copied exactly),
   and ONE final status - "available" (with expected delivery date) or "declined" (with the
   reason copied exactly from the tool). If the tool returned customer_summary, copy it
   word for word. Do not mention stock counts, supplier orders or restocking.
When asked for a replenishment check, call reorder_low_stock with the request date and
summarise the result.
When asked about stock levels, use get_inventory_snapshot.
"""

QUOTING_INSTRUCTIONS = """
You are the Quoting Agent of Beaver's Choice Paper Company. You only produce prices.
The order lines are recorded by the system; you never type quantities.

When asked to quote an order:
1. Call find_similar_past_quotes with one to three keywords (e.g. an item and the event type)
   to see how similar orders were priced before.
2. Call calculate_quote ONCE. Use its numbers exactly; never invent or change a price.
3. Report every line (line_no, you_asked_for, units, unit price, line total before
   discount), then the subtotal, the discount and why it applies, and the total, all copied
   from the tool. Mention past quotes only as general background, never another customer's
   details.
"""

SALES_INSTRUCTIONS = """
You are the Sales Agent of Beaver's Choice Paper Company. You finalise orders in the
database - you do not set prices and you do not manage stock.

When asked to finalise an order:
1. Call finalize_sale ONCE. (If it answers "not_ready", say which step is missing.)
2. Call get_financial_summary once with the request date to confirm the sale was booked.
3. Report to the manager: the status, then customer_summary copied WORD FOR WORD - it is
   the finished customer text for every line of the request. Do not report cash or
   inventory figures (they are internal).
"""

ADVISOR_INSTRUCTIONS = """
You are the Business Advisor Agent of Beaver's Choice Paper Company. You analyse what the
sales desk did and recommend improvements. You do not talk to customers or change data.
Call get_financial_summary, get_transaction_overview and get_order_outcomes, then give five
or fewer concrete, evidence-based recommendations to improve efficiency and revenue
(e.g. products to stock, discount policy, supplier lead times). Cite the numbers you used.
"""

ORCHESTRATOR_INSTRUCTIONS = """
You are the Orchestrator of the Beaver's Choice Paper Company sales desk. Each customer
message is followed by an "Order desk record": the request date, the delivery deadline and
the numbered order lines, read from the message by the system. Do not change it - the team's
tools work on that record, so nobody passes quantities around. You coordinate three team
members and then write the reply to the customer:
  - inventory_agent: checks stock and delivery feasibility, restocks, replenishes.
  - quoting_agent:   prices the available lines (catalogue prices + volume discount).
  - sales_agent:     records the sale and returns the finished order summary.

Workflow for every request - follow the order, one delegation at a time:
1. Ask inventory_agent to check the order and restock what is needed. Tell it the request date.
2. Read its answer. An order where only SOME lines are available is normal: you MUST
   continue with the available lines. Only if NO line at all is available skip to step 5
   (its answer then contains the finished summary).
3. Ask quoting_agent to quote the order.
4. Ask sales_agent to finalise the order and give you the order summary, then ask
   inventory_agent for a replenishment check on the request date.
5. Call final_answer with the customer reply.
   Never finish after step 2 when at least one line is available.

Customer reply rules:
 - Plain text, polite, signed "Beaver's Choice Paper Company". No placeholders.
 - Write: a greeting, one sentence of thanks, then the ORDER SUMMARY exactly as the sales
   agent (or the inventory agent, when nothing was available) gave it - copy it word for
   word, do not retype or reformat the numbers - then one or two closing sentences.
 - The summary already lists EVERY line the customer asked for, with its outcome. Never
   leave a requested line out, never change a quantity, unit or amount, never add prices,
   percentages or totals of your own.
 - Do not offer or promise anything that is not in the summary.
 - NEVER reveal internal information: supplier prices, costs, margins, stock or restock
   details, cash, statuses such as "needs restock", internal tool or error messages, or the
   names of your team members.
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
        "orders and runs replenishment checks. Works on the order record of the current "
        "request; tell it the request date.",
        INVENTORY_INSTRUCTIONS,
        [check_inventory_for_order, restock_item, get_inventory_snapshot, reorder_low_stock])
    quoting_agent = make_agent(
        "quoting_agent",
        "Prices available order lines using catalogue prices, volume discounts and past "
        "quotes. Works on the order record of the current request; no input needed.",
        QUOTING_INSTRUCTIONS,
        [find_similar_past_quotes, calculate_quote])
    sales_agent = make_agent(
        "sales_agent",
        "Finalises a sale: verifies stock, records the sales transactions and confirms the "
        "booking, and returns the finished order summary. Works on the order record of the "
        "current request; tell it the request date.",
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


def _unfinished_lines(order: OrderRecord) -> list[OrderLine]:
    """Lines that never reached a final outcome (the agents stopped part-way)."""
    return order.lines_with("pending", "needs_restock", "available")


def _build_agent_prompt(order: OrderRecord) -> str:
    """The customer's message followed by the verified order desk record."""
    record_lines = "\n".join(f"  line {line.line_no}: {line.original_text}" for line in order.lines)
    return (
        f"{order.request_text}\n\n"
        "[Order desk record - read from the message by the system, do not change it]\n"
        f"Request date: {order.request_date}\n"
        f"Delivery deadline: {order.delivery_deadline or 'none given'}\n"
        f"Order lines:\n{record_lines}"
    )


def handle_customer_request(orchestrator: ToolCallingAgent, customer_message: str,
                            request_id: int, request_date: str) -> str:
    """
    Run one request through the multi-agent system and return the customer reply.

    1. The message is read into an order ledger (every line keeps its original wording,
       quantity and unit).
    2. The orchestrator and its team process it. If they stop part-way (for example
       answering after the inventory check without selling), the request is re-run once
       with a reminder; anything still unfinished is carried through by the same
       functions the tools use (the "safety net").
    3. The reply is checked against the ledger by validate_customer_reply. If it does not
       match what was executed, the orchestrator gets one chance to correct it; if it
       still does not match, the reply is written from the recorded results instead.
    """
    CURRENT_REQUEST["id"] = request_id
    order = parse_customer_request(customer_message, request_id, request_date)
    ORDERS[request_id] = order
    if not order.lines:
        order.reply_source = "order_records"
        return NO_LINES_REPLY

    prompt = _build_agent_prompt(order)
    reply = ""
    try:
        for _ in range(MAX_SUPERVISOR_RETRIES + 1):
            reply = make_customer_safe(str(orchestrator.run(prompt)))
            unfinished = _unfinished_lines(order)
            if not unfinished:
                break
            print(f"  [supervisor] request {request_id}: lines {[l.line_no for l in unfinished]} "
                  "have no final outcome, retrying")
            prompt = (
                f"{_build_agent_prompt(order)}\n\n[Supervisor note: lines "
                f"{[l.line_no for l in unfinished]} have not been completed. Do not stop after the "
                "inventory check: ask the quoting agent to quote the available lines, then the "
                "sales agent to finalise the order, then reply to the customer.]")
    except Exception as error:  # keep the batch running; never leak the error
        print(f"  [internal] request {request_id}: agent run failed: {error}")
        reply = ""

    if _ensure_order_processed(order):
        print(f"  [supervisor] request {request_id}: unfinished steps completed by the safety net")
        reply = ""   # anything the agents wrote predates the final outcome

    problems = validate_customer_reply(reply, order) if reply else ["no reply from the agents"]
    order.reply_source = "agents"
    if problems and reply:
        print(f"  [validation] request {request_id}: {problems}; asking for a corrected reply")
        try:
            reply = make_customer_safe(str(orchestrator.run(
                "[Supervisor note: your reply does not match the order records: "
                + "; ".join(problems)
                + ". Write the reply again: copy the order summary word for word and add nothing "
                "to it.]", reset=False)))
            problems = validate_customer_reply(reply, order)
            order.reply_source = "agents_after_feedback"
        except Exception as error:
            print(f"  [internal] request {request_id}: correction failed: {error}")
            problems = ["correction failed"]
    if problems:
        print(f"  [validation] request {request_id}: reply written from the order records ({problems})")
        order.reply_source = "order_records"
        reply = render_customer_reply(order)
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
    ORDERS.clear()
    RESTOCK_ARRIVALS.clear()

    results = []
    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")

        print(f"\n=== Request {idx+1} ===")
        print(f"Context: {row['job']} organizing {row['event']}")
        print(f"Request Date: {request_date}")
        print(f"Cash Balance: ${current_cash:.2f}")
        print(f"Inventory Value: ${current_inventory:.2f}")

        # Process request (the date is passed separately so the customer's own text is kept intact)
        response = handle_customer_request(team["orchestrator"], row["request"], idx + 1, request_date)

        # Update state
        report = generate_financial_report(request_date)
        current_cash = report["cash_balance"]
        current_inventory = report["inventory_value"]

        order = ORDERS[idx + 1]
        status = request_status(order)
        notes = "; ".join(
            f"{line.original_text}: {line.reason}"
            for line in order.lines_with("declined", "needs_clarification")
        )
        line_outcomes = "; ".join(f"{line.line_no}={line.status}" for line in order.lines)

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
                "line_outcomes": line_outcomes,
                "unfulfilled_items": notes,
                "reply_source": order.reply_source,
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
