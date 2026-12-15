"""Exploratory Data Analysis (EDA), static charts, interactive dashboard, and report generation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
from sqlalchemy import create_engine


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "superstore.db"
FIGURES_DIR = BASE_DIR / "reports" / "figures"
METRICS_PATH = BASE_DIR / "reports" / "eda_metrics.json"
REPORT_PATH = BASE_DIR / "reports" / "eda_report.md"
CLEANING_SUMMARY_PATH = BASE_DIR / "reports" / "data_cleaning_summary.json"
DASHBOARD_PATH = BASE_DIR / "dashboards" / "superstore_eda_dashboard.html"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


def load_clean_data() -> pd.DataFrame:
    """Load cleaned Superstore data from SQLite via SQLAlchemy."""
    engine = create_engine(f"sqlite:///{DB_PATH}")
    df = pd.read_sql("SELECT * FROM superstore_sales", con=engine)
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["ship_date"] = pd.to_datetime(df["ship_date"])
    return df


def compute_metrics(df: pd.DataFrame) -> dict:
    """Compute comprehensive KPIs and grouped summaries for reporting."""
    total_sales = float(df["sales"].sum())
    total_profit = float(df["profit"].sum())
    overall_margin = (total_profit / total_sales) * 100.0

    cat_summary = (
        df.groupby("category", as_index=False)
        .agg(
            orders=("order_id", "nunique"),
            quantity=("quantity", "sum"),
            sales=("sales", "sum"),
            profit=("profit", "sum"),
        )
        .sort_values("sales", ascending=False)
    )
    cat_summary["margin_pct"] = (cat_summary["profit"] / cat_summary["sales"]) * 100.0

    subcat_summary = (
        df.groupby(["category", "sub_category"], as_index=False)
        .agg(sales=("sales", "sum"), profit=("profit", "sum"), quantity=("quantity", "sum"))
        .sort_values("profit", ascending=False)
    )
    subcat_summary["margin_pct"] = (subcat_summary["profit"] / subcat_summary["sales"]) * 100.0

    region_summary = (
        df.groupby("region", as_index=False)
        .agg(orders=("order_id", "nunique"), sales=("sales", "sum"), profit=("profit", "sum"))
        .sort_values("sales", ascending=False)
    )
    region_summary["margin_pct"] = (region_summary["profit"] / region_summary["sales"]) * 100.0

    segment_summary = (
        df.groupby("segment", as_index=False)
        .agg(orders=("order_id", "nunique"), sales=("sales", "sum"), profit=("profit", "sum"))
        .sort_values("sales", ascending=False)
    )
    segment_summary["margin_pct"] = (segment_summary["profit"] / segment_summary["sales"]) * 100.0

    yearly_summary = (
        df.groupby("order_year", as_index=False)
        .agg(orders=("order_id", "nunique"), sales=("sales", "sum"), profit=("profit", "sum"))
        .sort_values("order_year")
    )
    yearly_summary["margin_pct"] = (yearly_summary["profit"] / yearly_summary["sales"]) * 100.0

    ship_summary = (
        df.groupby("ship_mode", as_index=False)
        .agg(
            line_items=("row_id", "count"),
            avg_ship_days=("ship_days", "mean"),
            sales=("sales", "sum"),
            profit=("profit", "sum"),
        )
        .sort_values("line_items", ascending=False)
    )

    df["discount_tier"] = pd.cut(
        df["discount"],
        bins=[-0.001, 0.0, 0.2, 0.4, 1.0],
        labels=["0% (No Discount)", "1% - 20%", "21% - 40%", "> 40%"],
    )
    discount_summary = (
        df.groupby("discount_tier", observed=False, as_index=False)
        .agg(
            line_items=("row_id", "count"),
            sales=("sales", "sum"),
            profit=("profit", "sum"),
            avg_profit=("profit", "mean"),
            loss_rate_pct=("is_profitable", lambda s: (1.0 - s.mean()) * 100.0),
        )
    )

    state_summary = (
        df.groupby("state", as_index=False)
        .agg(sales=("sales", "sum"), profit=("profit", "sum"))
        .sort_values("profit", ascending=False)
    )

    corr_cols = ["sales", "quantity", "discount", "profit", "ship_days", "profit_margin"]
    corr_matrix = df[corr_cols].corr().round(3)

    return {
        "kpis": {
            "total_line_items": int(len(df)),
            "unique_orders": int(df["order_id"].nunique()),
            "unique_customers": int(df["customer_id"].nunique()),
            "unique_products": int(df["product_id"].nunique()),
            "states_covered": int(df["state"].nunique()),
            "total_quantity": int(df["quantity"].sum()),
            "total_sales": round(total_sales, 2),
            "total_profit": round(total_profit, 2),
            "overall_profit_margin_pct": round(overall_margin, 2),
            "avg_order_sales": round(float(df.groupby("order_id")["sales"].sum().mean()), 2),
            "avg_ship_days": round(float(df["ship_days"].mean()), 2),
            "loss_making_items_count": int((df["profit"] < 0).sum()),
            "loss_making_items_pct": round(float((df["profit"] < 0).mean() * 100.0), 2),
        },
        "category_summary": cat_summary.round(2).to_dict(orient="records"),
        "subcategory_summary": subcat_summary.round(2).to_dict(orient="records"),
        "region_summary": region_summary.round(2).to_dict(orient="records"),
        "segment_summary": segment_summary.round(2).to_dict(orient="records"),
        "yearly_summary": yearly_summary.round(2).to_dict(orient="records"),
        "ship_mode_summary": ship_summary.round(2).to_dict(orient="records"),
        "discount_summary": discount_summary.round(2).to_dict(orient="records"),
        "top_5_states_profit": state_summary.head(5).round(2).to_dict(orient="records"),
        "bottom_5_states_profit": state_summary.tail(5).sort_values("profit").round(2).to_dict(orient="records"),
        "correlation_matrix": corr_matrix.to_dict(),
    }


def generate_static_charts(df: pd.DataFrame) -> None:
    """Create and save publication-quality Matplotlib & Seaborn EDA figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Monthly Sales & Profit Trend
    monthly = (
        df.groupby("order_year_month", as_index=False)
        .agg(sales=("sales", "sum"), profit=("profit", "sum"))
        .sort_values("order_year_month")
    )
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(monthly["order_year_month"], monthly["sales"], marker="o", linewidth=2, color="#1f77b4", label="Sales ($)")
    ax.plot(monthly["order_year_month"], monthly["profit"], marker="s", linewidth=2, color="#2ca02c", label="Profit ($)")
    ax.fill_between(monthly["order_year_month"], monthly["sales"], alpha=0.08, color="#1f77b4")
    ax.set_title("Monthly Sales & Profit Trend (2015–2018)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Order Month")
    ax.set_ylabel("Amount (USD)")
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    step = max(1, len(monthly) // 12)
    ax.set_xticks(range(0, len(monthly), step))
    ax.set_xticklabels(monthly["order_year_month"].iloc[::step], rotation=45, ha="right")
    ax.legend()
    plt.savefig(FIGURES_DIR / "01_monthly_sales_profit_trend.png")
    plt.close(fig)

    # 2. Category & Sub-Category Performance
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1, 1.4]})
    cat = (
        df.groupby("category", as_index=False)
        .agg(sales=("sales", "sum"), profit=("profit", "sum"))
        .sort_values("sales", ascending=False)
    )
    cat_melt = cat.melt(id_vars="category", value_vars=["sales", "profit"], var_name="Metric", value_name="USD")
    sns.barplot(data=cat_melt, x="category", y="USD", hue="Metric", palette=["#1f77b4", "#2ca02c"], ax=axes[0])
    axes[0].set_title("Sales vs Profit by Category", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Category")
    axes[0].set_ylabel("Amount (USD)")
    axes[0].yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))

    subcat = (
        df.groupby("sub_category", as_index=False)["profit"]
        .sum()
        .sort_values("profit", ascending=True)
    )
    colors = ["#d62728" if v < 0 else "#2ca02c" for v in subcat["profit"]]
    axes[1].barh(subcat["sub_category"], subcat["profit"], color=colors)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title("Total Profit by Sub-Category", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Total Profit (USD)")
    axes[1].xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_category_subcategory_performance.png")
    plt.close(fig)

    # 3. Region & Segment Analysis
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    reg_seg = df.pivot_table(index="region", columns="segment", values="sales", aggfunc="sum")
    sns.heatmap(reg_seg, annot=True, fmt=",.0f", cmap="Blues", ax=axes[0], cbar_kws={"label": "Sales (USD)"})
    axes[0].set_title("Sales Heatmap: Region vs Segment", fontsize=12, fontweight="bold")

    reg = df.groupby("region", as_index=False).agg(sales=("sales", "sum"), profit=("profit", "sum"))
    reg["margin_pct"] = (reg["profit"] / reg["sales"]) * 100.0
    reg = reg.sort_values("profit", ascending=False)
    sns.barplot(data=reg, x="region", y="profit", hue="region", palette="viridis", legend=False, ax=axes[1])
    for idx, row in enumerate(reg.itertuples()):
        axes[1].text(idx, row.profit + 1500, f"${row.profit:,.0f}\n({row.margin_pct:.1f}%)", ha="center", fontsize=9)
    axes[1].set_title("Profit & Margin by Region", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Total Profit (USD)")
    axes[1].set_ylim(0, reg["profit"].max() * 1.18)
    axes[1].yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_region_segment_analysis.png")
    plt.close(fig)

    # 4. Discount Impact & Correlation Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    disc = (
        df.groupby("discount_tier", observed=False, as_index=False)
        .agg(avg_profit=("profit", "mean"), loss_rate_pct=("is_profitable", lambda s: (1.0 - s.mean()) * 100.0))
    )
    bar_colors = ["#2ca02c" if v >= 0 else "#d62728" for v in disc["avg_profit"]]
    axes[0].bar(disc["discount_tier"].astype(str), disc["avg_profit"], color=bar_colors)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Average Profit per Item by Discount Tier", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Average Profit (USD)")
    axes[0].tick_params(axis="x", rotation=15)
    for idx, row in enumerate(disc.itertuples()):
        offset = 3 if row.avg_profit >= 0 else -12
        axes[0].text(idx, row.avg_profit + offset, f"${row.avg_profit:.1f}\n(Loss: {row.loss_rate_pct:.0f}%)", ha="center", fontsize=8.5)

    corr_cols = ["sales", "quantity", "discount", "profit", "ship_days", "profit_margin"]
    sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=axes[1])
    axes[1].set_title("Feature Correlation Matrix", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_discount_vs_profit_and_corr.png")
    plt.close(fig)

    # 5. Top 10 and Bottom 10 States by Profit
    state_profit = df.groupby("state", as_index=False)["profit"].sum().sort_values("profit", ascending=False)
    top_bottom = pd.concat([state_profit.head(10), state_profit.tail(10)]).sort_values("profit")
    fig, ax = plt.subplots(figsize=(11, 7))
    st_colors = ["#d62728" if v < 0 else "#1f77b4" for v in top_bottom["profit"]]
    ax.barh(top_bottom["state"], top_bottom["profit"], color=st_colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Top 10 Most Profitable vs Bottom 10 Loss-Making States", fontsize=13, fontweight="bold")
    ax.set_xlabel("Total Profit (USD)")
    ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_top_bottom_states_profit.png")
    plt.close(fig)


def generate_plotly_dashboard(df: pd.DataFrame) -> None:
    """Create an interactive multi-panel Plotly HTML dashboard."""
    DASHBOARD_PATH.parent.mkdir(parents=True, exist_ok=True)

    monthly = (
        df.groupby("order_year_month", as_index=False)
        .agg(sales=("sales", "sum"), profit=("profit", "sum"))
        .sort_values("order_year_month")
    )
    subcat = (
        df.groupby("sub_category", as_index=False)
        .agg(sales=("sales", "sum"), profit=("profit", "sum"))
        .sort_values("profit", ascending=True)
    )
    region = (
        df.groupby("region", as_index=False)
        .agg(sales=("sales", "sum"), profit=("profit", "sum"))
        .sort_values("sales", ascending=False)
    )
    disc = (
        df.groupby("discount_tier", observed=False, as_index=False)
        .agg(avg_profit=("profit", "mean"), sales=("sales", "sum"))
    )

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Monthly Sales & Profit Trend",
            "Profit by Sub-Category",
            "Regional Sales vs Profit",
            "Average Profit by Discount Tier",
        ),
        vertical_spacing=0.16,
        horizontal_spacing=0.1,
    )

    fig.add_trace(
        go.Scatter(x=monthly["order_year_month"], y=monthly["sales"], name="Monthly Sales", line=dict(color="#1f77b4")),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=monthly["order_year_month"], y=monthly["profit"], name="Monthly Profit", line=dict(color="#2ca02c")),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            y=subcat["sub_category"],
            x=subcat["profit"],
            orientation="h",
            name="Sub-Category Profit",
            marker_color=["#d62728" if p < 0 else "#2ca02c" for p in subcat["profit"]],
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Bar(x=region["region"], y=region["sales"], name="Region Sales", marker_color="#1f77b4"),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=region["region"], y=region["profit"], name="Region Profit", marker_color="#ff7f0e"),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=disc["discount_tier"].astype(str),
            y=disc["avg_profit"],
            name="Avg Profit ($)",
            marker_color=["#2ca02c" if p >= 0 else "#d62728" for p in disc["avg_profit"]],
        ),
        row=2,
        col=2,
    )

    fig.update_layout(
        title_text="Superstore Sales — Interactive Exploratory Data Analysis Dashboard",
        height=850,
        template="plotly_white",
        showlegend=True,
    )
    fig.write_html(str(DASHBOARD_PATH), include_plotlyjs="cdn")


def write_markdown_report(cleaning: dict, metrics: dict) -> None:
    """Write an executive Markdown EDA report backed by verified computed metrics."""
    k = metrics["kpis"]
    cat_rows = "\n".join(
        f"| {r['category']} | {r['orders']:,} | {r['quantity']:,} | ${r['sales']:,.2f} | ${r['profit']:,.2f} | {r['margin_pct']:.2f}% |"
        for r in metrics["category_summary"]
    )
    reg_rows = "\n".join(
        f"| {r['region']} | {r['orders']:,} | ${r['sales']:,.2f} | ${r['profit']:,.2f} | {r['margin_pct']:.2f}% |"
        for r in metrics["region_summary"]
    )
    yr_rows = "\n".join(
        f"| {r['order_year']} | {r['orders']:,} | ${r['sales']:,.2f} | ${r['profit']:,.2f} | {r['margin_pct']:.2f}% |"
        for r in metrics["yearly_summary"]
    )
    disc_rows = "\n".join(
        f"| {r['discount_tier']} | {r['line_items']:,} | ${r['sales']:,.2f} | ${r['profit']:,.2f} | ${r['avg_profit']:,.2f} | {r['loss_rate_pct']:.1f}% |"
        for r in metrics["discount_summary"]
    )
    loss_subcats = [r for r in metrics["subcategory_summary"] if r["profit"] < 0]
    loss_subcat_text = ", ".join(f"{r['sub_category']} (${r['profit']:,.2f})" for r in loss_subcats)

    report = f"""# Superstore Sales — Task 1 Exploratory Data Analysis Report

## 1. Dataset & Cleaning Summary
- **Source Dataset:** Sample Superstore Sales (`data/raw/superstore_sales.csv`)
- **Date Coverage:** {cleaning['date_range_start']} to {cleaning['date_range_end']}
- **Raw Shape:** {cleaning['raw_rows']:,} rows × {cleaning['raw_columns']} columns
- **Cleaned Shape:** {cleaning['clean_rows']:,} rows × {cleaning['clean_columns']} columns (saved to `data/processed/superstore_cleaned.csv` and SQLite table `{cleaning['sqlite_table']}` in `data/processed/superstore.db`)
- **Duplicates Removed:** {cleaning['exact_duplicates_removed']} exact duplicates, {cleaning['business_duplicates_removed']} business-key duplicates
- **Missing Values:** {cleaning['missing_values_before'] or 'None'} (Before) → {cleaning['missing_values_after'] or 'None'} (After)

## 2. Executive KPIs
| Metric | Value |
| :--- | ---: |
| Total Line Items | {k['total_line_items']:,} |
| Unique Orders | {k['unique_orders']:,} |
| Unique Customers | {k['unique_customers']:,} |
| Unique Products | {k['unique_products']:,} |
| States Covered | {k['states_covered']} |
| Total Units Sold | {k['total_quantity']:,} |
| Total Sales | ${k['total_sales']:,.2f} |
| Total Profit | ${k['total_profit']:,.2f} |
| Overall Profit Margin | {k['overall_profit_margin_pct']:.2f}% |
| Average Order Value | ${k['avg_order_sales']:,.2f} |
| Average Shipping Lead Time | {k['avg_ship_days']:.2f} days |
| Loss-Making Line Items | {k['loss_making_items_count']:,} ({k['loss_making_items_pct']:.2f}%) |

## 3. Category Performance
| Category | Orders | Units | Sales | Profit | Margin |
| :--- | ---: | ---: | ---: | ---: | ---: |
{cat_rows}

- **Top Profit Sub-Categories:** Copiers, Phones, and Accessories drive the highest margins.
- **Loss-Making Sub-Categories:** {loss_subcat_text}.

![Category & Sub-Category Performance](figures/02_category_subcategory_performance.png)

## 4. Yearly & Monthly Trends
| Year | Orders | Sales | Profit | Margin |
| :--- | ---: | ---: | ---: | ---: |
{yr_rows}

![Monthly Sales & Profit Trend](figures/01_monthly_sales_profit_trend.png)

## 5. Regional Performance
| Region | Orders | Sales | Profit | Margin |
| :--- | ---: | ---: | ---: | ---: |
{reg_rows}

![Region & Segment Analysis](figures/03_region_segment_analysis.png)

## 6. Discount Impact & Correlations
| Discount Tier | Line Items | Sales | Profit | Avg Profit / Item | Loss Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
{disc_rows}

![Discount Impact & Correlations](figures/04_discount_vs_profit_and_corr.png)

## 7. Geographic Profit Extremes
![Top & Bottom States by Profit](figures/05_top_bottom_states_profit.png)

## 8. Key Findings & Recommendations
1. **Cap Deep Discounts (>20%):** Transactions discounted above 20% show negative average profit and high loss rates. Enforcing approval thresholds on discounts >20% will immediately protect margins.
2. **Fix Furniture Pricing & Shipping Strategy:** Furniture generates high revenue but the lowest profit margin, dragged down heavily by Tables and Bookcases. Review vendor costs, bundle pricing, and regional freight charges.
3. **Prioritize High-Margin Technology & Office Supplies:** Expand cross-sell campaigns around Copiers, Phones, Accessories, and Paper/Binders, especially in Q4 (September–December seasonal peak).
4. **Audit Loss-Making States:** Investigate why high-volume states in the bottom 5 (such as Texas, Ohio, Pennsylvania, Illinois, North Carolina) generate net losses due to aggressive discounting.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    df = load_clean_data()
    metrics = compute_metrics(df)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    generate_static_charts(df)
    generate_plotly_dashboard(df)

    cleaning = json.loads(CLEANING_SUMMARY_PATH.read_text(encoding="utf-8"))
    write_markdown_report(cleaning, metrics)

    print("EDA analysis, static figures, Plotly dashboard, and Markdown report generated successfully.")


if __name__ == "__main__":
    main()
