"""Creates sales_data.csv: synthetic but realistic retail orders.

Patterns are planted on purpose so the agents have something to find:
  - "Wired Headphones" declines steadily, "Smart Watch" grows
  - Q4 (festive season) is stronger than the rest of the year
  - sales in the West region drop from July 2025
  - five unusually large bulk orders
  - a few missing values and duplicate rows

Run:  python sample_data/generate_sample_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

# product: (category, unit price, popularity)
PRODUCTS = {
    "Laptop Pro 14": ("Electronics", 1199.0, 5),
    "Smart Watch": ("Electronics", 249.0, 8),
    "Wireless Earbuds": ("Electronics", 129.0, 12),
    "Wired Headphones": ("Electronics", 59.0, 12),
    "Office Chair": ("Furniture", 289.0, 6),
    "Standing Desk": ("Furniture", 549.0, 4),
    "Bookshelf": ("Furniture", 159.0, 5),
    "Desk Lamp": ("Home", 45.0, 10),
    "Coffee Maker": ("Home", 99.0, 9),
    "Air Purifier": ("Home", 199.0, 6),
    "Notebook Pack": ("Stationery", 14.0, 14),
    "Gel Pen Set": ("Stationery", 9.0, 14),
}
SEGMENTS = ["Consumer", "Corporate", "Small Business"]
REGIONS = ["North", "South", "East", "West"]
CHANNELS = ["Online", "Retail Store", "Partner"]
SEASON = {1: .85, 2: .85, 3: .95, 4: .95, 5: 1, 6: 1, 7: .95, 8: 1, 9: 1.05, 10: 1.2, 11: 1.45, 12: 1.5}


def product_weights(month_index: int) -> np.ndarray:
    weights = []
    for name, (_, _, popularity) in PRODUCTS.items():
        if name == "Wired Headphones":
            popularity *= max(0.15, 1 - 0.038 * month_index)
        if name == "Smart Watch":
            popularity *= 1 + 0.05 * month_index
        weights.append(popularity)
    weights = np.array(weights)
    return weights / weights.sum()


def build() -> pd.DataFrame:
    customers = {f"CUST-{i:04d}": (rng.choice(SEGMENTS, p=[.55, .2, .25]), rng.choice(REGIONS, p=[.3, .25, .2, .25]))
                 for i in range(1, 421)}
    ids = list(customers)
    names = list(PRODUCTS)
    rows, order_number = [], 10001

    for month_index, month in enumerate(pd.date_range("2024-01-01", "2025-12-01", freq="MS")):
        orders = int(rng.poisson(75 * SEASON[month.month] * (1 + 0.008 * month_index)))
        days = np.sort(rng.integers(1, month.days_in_month + 1, orders))
        for day in days:
            customer = ids[rng.integers(len(ids))]
            segment, region = customers[customer]
            if region == "West" and month >= pd.Timestamp("2025-07-01") and rng.random() < 0.45:
                continue  # lost West orders
            order_date = month.replace(day=int(day))
            channel = rng.choice(CHANNELS, p=[.55, .3, .15])
            lines = rng.choice([1, 2, 3], p=[.65, .25, .1])
            for product in rng.choice(names, size=lines, replace=False, p=product_weights(month_index)):
                category, list_price, _ = PRODUCTS[product]
                quantity = int(rng.integers(2, 9) if segment == "Corporate" else rng.integers(1, 4))
                discount = rng.choice([0, .05, .1], p=[.7, .2, .1])
                price = round(list_price * (1 - discount), 2)
                rows.append([f"ORD-{order_number}", order_date, customer, segment, product, category,
                             quantity, price, region, channel])
            order_number += 1

    df = pd.DataFrame(rows, columns=["Order ID", "Order Date", "Customer ID", "Customer Segment", "Product",
                                     "Category", "Quantity", "Unit Price", "Region", "Sales Channel"])
    df.loc[rng.choice(df.index, 5, replace=False), "Quantity"] = [60, 75, 80, 90, 120]  # bulk orders
    df.insert(8, "Revenue", (df["Quantity"] * df["Unit Price"]).round(2))
    df.loc[rng.choice(df.index, 18, replace=False), "Region"] = np.nan
    df.loc[rng.choice(df.index, 12, replace=False), "Customer Segment"] = np.nan
    df = pd.concat([df, df.sample(8, random_state=1)]).sort_values(["Order Date", "Order ID"])
    df["Order Date"] = df["Order Date"].dt.strftime("%Y-%m-%d")
    return df


if __name__ == "__main__":
    output = Path(__file__).with_name("sales_data.csv")
    data = build()
    data.to_csv(output, index=False)
    print(f"Wrote {len(data):,} rows to {output}")
