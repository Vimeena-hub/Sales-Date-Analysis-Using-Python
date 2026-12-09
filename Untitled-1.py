# ==============================================================================
# MODULE 02 | Week 2 — Sales Data Analysis Using Python
# Tools: Python, Google Colab, Pandas, NumPy, Matplotlib
# ==============================================================================

import glob
import io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------
# Objective 1 & 2: Import CSV File(s), Combine When Needed, and Clean Data
# ------------------------------------------------------------------------------
# For a single CSV file, you can load it directly like this:
# df = pd.read_csv("sales_data.csv")

# Combine multiple CSV files if present (e.g., sales_part1.csv, sales_part2.csv)
csv_files = sorted(glob.glob("sales_*.csv"))

if len(csv_files) > 0:
  dataframes = [pd.read_csv(file) for file in csv_files]
  df = pd.concat(dataframes, ignore_index=True)
  print(f"Loaded and combined {len(csv_files)} CSV files.")
else:
  # Sample real-world style sales dataset for immediate execution
  sample_data = """Order_ID,Date,City,Product,Quantity,Unit_Price
ORD001,2026-01-05,Madurai,Wireless Headset,2,3500
ORD002,2026-01-14,Chennai,Mechanical Keyboard,4,4800
ORD003,2026-02-02,Coimbatore,Gaming Mouse,3,2200
ORD004,2026-02-19,Madurai,Mechanical Keyboard,,4800
ORD005,2026-03-07,Bengaluru,4K Monitor,2,24000
ORD006,2026-03-18,Chennai,Wireless Headset,5,3500
ORD007,2026-03-18,Chennai,Wireless Headset,5,3500
ORD008,2026-04-04,Coimbatore,USB-C Hub,6,
ORD009,2026-04-21,Bengaluru,Gaming Mouse,4,2200
ORD010,2026-05-09,Madurai,4K Monitor,1,24000
ORD011,2026-05-25,Chennai,USB-C Hub,3,1800
ORD012,2026-06-11,Bengaluru,Wireless Headset,4,3500
"""
  df = pd.read_csv(io.StringIO(sample_data))
  print("Using sample dataset. Replace with your own CSV file(s) when ready.")

print("\n--- Dataset Overview (Before Cleaning) ---")
print(df.info())
print("\nMissing Values Before Cleaning:\n", df.isnull().sum())

# Remove exact duplicate rows
df = df.drop_duplicates().copy()

# Clean string columns
for col in df.select_dtypes(include="object").columns:
  df[col] = df[col].astype(str).str.strip()

# Parse Date column and drop invalid dates
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Date"])

# Convert numeric fields and handle missing values
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Unit_Price"] = pd.to_numeric(df["Unit_Price"], errors="coerce")

# Fill missing Quantity with median (or 1 if all are missing)
quantity_median = df["Quantity"].median()
df["Quantity"] = df["Quantity"].fillna(
    1 if pd.isna(quantity_median) else quantity_median
)

# Fill missing Unit_Price using product-level median, then overall median
df["Unit_Price"] = df["Unit_Price"].fillna(
    df.groupby("Product")["Unit_Price"].transform("median")
)
df["Unit_Price"] = df["Unit_Price"].fillna(df["Unit_Price"].median())

# Compute Total_Sales using NumPy and extract Month using Pandas
df["Total_Sales"] = np.multiply(df["Quantity"], df["Unit_Price"])
df["Month"] = df["Date"].dt.to_period("M").astype(str)

print("\nMissing Values After Cleaning:\n", df.isnull().sum())
print("\n--- Cleaned Data Sample ---")
print(df.head())

# ------------------------------------------------------------------------------
# Objective 1 & 3: Analyze Trends, Top-Selling Products, and Sales by City
# ------------------------------------------------------------------------------
monthly_sales = df.groupby("Month")["Total_Sales"].sum().sort_index()
top_products = (
    df.groupby("Product")["Total_Sales"].sum().sort_values(ascending=False)
)
city_sales = df.groupby("City")["Total_Sales"].sum().sort_values(ascending=False)

print("\n--- Monthly Sales ---")
print(monthly_sales)

print("\n--- Top-Selling Products (by Revenue) ---")
print(top_products)

print("\n--- Sales by City ---")
print(city_sales)

# Business Insights Summary
total_revenue = np.sum(df["Total_Sales"])
top_month = monthly_sales.idxmax()
top_month_val = monthly_sales.max()
best_product = top_products.idxmax()
best_product_val = top_products.max()
best_city = city_sales.idxmax()
best_city_val = city_sales.max()

print("\n--- Key Business Insights ---")
print(f"Total Revenue: {total_revenue:,.2f}")
print(f"Peak Sales Month: {top_month} ({top_month_val:,.2f})")
print(f"Top-Selling Product: {best_product} ({best_product_val:,.2f})")
print(f"Highest Sales City: {best_city} ({best_city_val:,.2f})")

# ------------------------------------------------------------------------------
# Objective 3 & 4: Create Charts with Matplotlib
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(10, 14))

# 1. Monthly Sales Trend
axes[0].plot(
    monthly_sales.index,
    monthly_sales.values,
    marker="o",
    linewidth=2,
    color="#1f77b4",
)
axes[0].set_title("Monthly Sales Trend", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Month")
axes[0].set_ylabel("Total Sales")
axes[0].grid(True, linestyle="--", alpha=0.5)

# 2. Top-Selling Products
axes[1].bar(top_products.index, top_products.values, color="#2ca02c")
axes[1].set