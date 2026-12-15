"""Data cleaning, feature engineering, and SQLite loading for Superstore Sales."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "superstore_sales.csv"
PROCESSED_CSV_PATH = BASE_DIR / "data" / "processed" / "superstore_cleaned.csv"
DB_PATH = BASE_DIR / "data" / "processed" / "superstore.db"
SUMMARY_PATH = BASE_DIR / "reports" / "data_cleaning_summary.json"


def load_raw_dataset(path: Path) -> pd.DataFrame:
    """Load raw CSV with UTF-8 fallback to Windows-1252."""
    for encoding in ("utf-8", "windows-1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Unable to decode dataset at {path}")


def to_snake_case(columns: pd.Index) -> list[str]:
    """Convert column names to clean snake_case identifiers."""
    return [
        col.strip().lower().replace(" ", "_").replace("-", "_")
        for col in columns
    ]


def clean_superstore_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw Superstore data, engineer features, and collect audit metrics."""
    raw_rows, raw_cols = df.shape
    missing_before = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}
    exact_dups = int(df.duplicated().sum())

    cleaned = df.copy()
    cleaned.columns = to_snake_case(cleaned.columns)

    # Trim whitespace on object/string columns
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype("string").str.strip()

    # Check business-key duplicates excluding row_id
    business_cols = [c for c in cleaned.columns if c != "row_id"]
    business_dups = int(cleaned.duplicated(subset=business_cols).sum())

    if exact_dups > 0:
        cleaned = cleaned.drop_duplicates()
    if business_dups > 0:
        cleaned = cleaned.drop_duplicates(subset=business_cols, keep="first")

    # Parse date columns
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], errors="coerce")
    cleaned["ship_date"] = pd.to_datetime(cleaned["ship_date"], errors="coerce")

    # Standardize postal_code as 5-digit zero-padded string where present
    if "postal_code" in cleaned.columns:
        postal_numeric = pd.to_numeric(cleaned["postal_code"], errors="coerce")
        cleaned["postal_code"] = postal_numeric.apply(
            lambda x: f"{int(x):05d}" if pd.notna(x) else "05401"
        )

    # Ensure numeric columns have expected dtypes
    for num_col in ("sales", "quantity", "discount", "profit"):
        cleaned[num_col] = pd.to_numeric(cleaned[num_col], errors="coerce")

    # Feature engineering
    cleaned["order_year"] = cleaned["order_date"].dt.year
    cleaned["order_month"] = cleaned["order_date"].dt.month
    cleaned["order_month_name"] = cleaned["order_date"].dt.strftime("%b")
    cleaned["order_year_month"] = cleaned["order_date"].dt.to_period("M").astype(str)
    cleaned["order_quarter"] = "Q" + cleaned["order_date"].dt.quarter.astype(str)
    cleaned["ship_days"] = (cleaned["ship_date"] - cleaned["order_date"]).dt.days
    cleaned["profit_margin"] = np.where(
        cleaned["sales"] != 0,
        cleaned["profit"] / cleaned["sales"],
        0.0,
    )
    cleaned["is_profitable"] = cleaned["profit"] > 0

    missing_after = {
        col: int(cnt) for col, cnt in cleaned.isna().sum().items() if cnt > 0
    }

    summary = {
        "raw_rows": int(raw_rows),
        "raw_columns": int(raw_cols),
        "clean_rows": int(cleaned.shape[0]),
        "clean_columns": int(cleaned.shape[1]),
        "exact_duplicates_removed": exact_dups,
        "business_duplicates_removed": business_dups,
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "date_range_start": cleaned["order_date"].min().strftime("%Y-%m-%d"),
        "date_range_end": cleaned["order_date"].max().strftime("%Y-%m-%d"),
        "negative_ship_days_count": int((cleaned["ship_days"] < 0).sum()),
    }
    return cleaned, summary


def save_to_sqlite(df: pd.DataFrame, db_path: Path, table_name: str = "superstore_sales") -> dict:
    """Persist cleaned dataset to SQLite using SQLAlchemy and verify row count."""
    engine = create_engine(f"sqlite:///{db_path}")
    df_sql = df.copy()
    df_sql["order_date"] = df_sql["order_date"].dt.strftime("%Y-%m-%d")
    df_sql["ship_date"] = df_sql["ship_date"].dt.strftime("%Y-%m-%d")
    df_sql.to_sql(table_name, con=engine, if_exists="replace", index=False)

    with engine.connect() as conn:
        row = conn.execute(
            text(
                f"SELECT COUNT(*) AS rows, ROUND(SUM(sales), 2) AS total_sales, "
                f"ROUND(SUM(profit), 2) AS total_profit FROM {table_name}"
            )
        ).mappings().one()
    return {
        "sqlite_table": table_name,
        "sqlite_rows": int(row["rows"]),
        "sqlite_total_sales": float(row["total_sales"]),
        "sqlite_total_profit": float(row["total_profit"]),
    }


def main() -> None:
    PROCESSED_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_dataset(RAW_PATH)
    cleaned_df, summary = clean_superstore_data(raw_df)
    cleaned_df.to_csv(PROCESSED_CSV_PATH, index=False)

    db_stats = save_to_sqlite(cleaned_df, DB_PATH)
    summary.update(db_stats)

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Data cleaning completed successfully.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
