import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model import ProfitPredictionModel


st.set_page_config(
    page_title="Global Superstore Analytics",
    page_icon="📊",
    layout="wide"
)


@st.cache_data
def load_data():
    path = PROJECT_ROOT / "data" / "processed" / "superstore_clean.csv"
    if not path.exists():
        path = PROJECT_ROOT / "data" / "raw" / "superstore.csv"

    df = pd.read_csv(path)
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )

    if "order_date" in df.columns:
        df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

    return df


@st.cache_resource
def load_model():
    return ProfitPredictionModel(
        PROJECT_ROOT / "models" / "best_profit_model.pkl"
    )


df = load_data()

st.title("🌍 Global Superstore Analytics")
st.caption("Sales Analysis • Profitability • Business Intelligence • Profit Prediction")

# Sidebar filters
st.sidebar.header("Filters")

def options(col):
    return sorted(df[col].dropna().astype(str).unique().tolist())

categories = st.sidebar.multiselect(
    "Category",
    options("category") if "category" in df.columns else [],
    default=options("category") if "category" in df.columns else []
)

markets = st.sidebar.multiselect(
    "Market",
    options("market") if "market" in df.columns else [],
    default=options("market") if "market" in df.columns else []
)

regions = st.sidebar.multiselect(
    "Region",
    options("region") if "region" in df.columns else [],
    default=options("region") if "region" in df.columns else []
)

filtered = df.copy()

if categories:
    filtered = filtered[filtered["category"].astype(str).isin(categories)]
if markets:
    filtered = filtered[filtered["market"].astype(str).isin(markets)]
if regions:
    filtered = filtered[filtered["region"].astype(str).isin(regions)]

# KPIs
total_sales = filtered["sales"].sum()
total_profit = filtered["profit"].sum()
total_orders = filtered["order_id"].nunique()
total_quantity = filtered["quantity"].sum()
margin = (total_profit / total_sales * 100) if total_sales else 0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Sales", f"${total_sales:,.0f}")
c2.metric("Total Profit", f"${total_profit:,.0f}")
c3.metric("Orders", f"{total_orders:,}")
c4.metric("Quantity", f"{total_quantity:,}")
c5.metric("Profit Margin", f"{margin:.2f}%")

st.divider()

# Trend
if "order_date" in filtered.columns:
    monthly = (
        filtered.set_index("order_date")
        .resample("ME")
        .agg(sales=("sales", "sum"), profit=("profit", "sum"))
        .reset_index()
    )

    fig = px.line(
        monthly,
        x="order_date",
        y=["sales", "profit"],
        title="Monthly Sales & Profit Trend",
        markers=True
    )
    st.plotly_chart(fig, use_container_width=True)

# Category / Region
c1, c2 = st.columns(2)

cat = (
    filtered.groupby("category", as_index=False)
    .agg(sales=("sales", "sum"), profit=("profit", "sum"))
)
fig_cat = px.bar(
    cat,
    x="category",
    y=["sales", "profit"],
    barmode="group",
    title="Sales & Profit by Category"
)
c1.plotly_chart(fig_cat, use_container_width=True)

if "region" in filtered.columns:
    reg = (
        filtered.groupby("region", as_index=False)
        .agg(sales=("sales", "sum"), profit=("profit", "sum"))
        .sort_values("profit", ascending=False)
    )
    fig_reg = px.bar(
        reg,
        x="region",
        y="profit",
        title="Profit by Region"
    )
    c2.plotly_chart(fig_reg, use_container_width=True)

# Top products
if "product_name" in filtered.columns:
    top_products = (
        filtered.groupby("product_name", as_index=False)["sales"]
        .sum()
        .sort_values("sales", ascending=False)
        .head(10)
    )
    fig_prod = px.bar(
        top_products.sort_values("sales"),
        x="sales",
        y="product_name",
        orientation="h",
        title="Top 10 Products by Sales"
    )
    st.plotly_chart(fig_prod, use_container_width=True)

# Prediction
st.divider()
st.header("🤖 Profit Prediction")

try:
    model = load_model()

    left, right = st.columns(2)

    with left:
        sales = st.number_input("Sales", min_value=0.0, value=500.0)
        quantity = st.number_input("Quantity", min_value=1, value=2)
        discount = st.number_input(
            "Discount",
            min_value=0.0,
            max_value=1.0,
            value=0.10,
            step=0.01
        )
        shipping_cost = st.number_input(
            "Shipping Cost",
            min_value=0.0,
            value=20.0
        )

    with right:
        category = st.selectbox("Category", options("category"))
        sub_category = st.selectbox("Sub Category", options("sub_category"))
        segment = st.selectbox("Segment", options("segment"))
        region = st.selectbox("Region", options("region"))
        ship_mode = st.selectbox("Ship Mode", options("ship_mode"))
        order_priority = st.selectbox("Order Priority", options("order_priority"))
        market = st.selectbox("Market", options("market"))

    if st.button("Predict Profit", type="primary"):
        payload = {
            "sales": sales,
            "quantity": quantity,
            "discount": discount,
            "shipping_cost": shipping_cost,
            "category": category,
            "sub_category": sub_category,
            "segment": segment,
            "region": region,
            "ship_mode": ship_mode,
            "order_priority": order_priority,
            "market": market
        }

        prediction = model.predict(payload)[0]
        st.success(f"Predicted Profit: ${prediction:,.2f}")

except FileNotFoundError:
    st.warning(
        "The trained model is not available yet. "
        "Run the notebook training cells first."
    )
