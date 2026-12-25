"""Data loading, synthetic date-offset normalization, geospatial features, and outlier removal."""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd

from src.config import DATA_PATH, FACTORIES, PRODUCT_FACTORY_MAP, STATE_COORDS

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {
    "Row ID",
    "Order ID",
    "Order Date",
    "Ship Date",
    "Ship Mode",
    "Customer ID",
    "Country/Region",
    "State/Province",
    "Region",
    "Product Name",
    "Division",
    "Sales",
    "Units",
    "Gross Profit",
    "Cost",
}


def haversine_km(lat1: np.ndarray | float, lon1: np.ndarray | float,
                 lat2: np.ndarray | float, lon2: np.ndarray | float) -> np.ndarray | float:
    """Compute great-circle distance in kilometers using the Haversine formula."""
    r = 6371.0088
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_and_prepare_data(
    csv_path=DATA_PATH,
    remove_outliers: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load dataset, normalize synthetic ship-date offsets, map factories, and remove extreme outliers.

    Returns:
        df_clean: Cleaned DataFrame ready for modeling and simulation.
        df_raw_enriched: Full DataFrame before outlier removal (for auditability).
        audit: Dictionary summarizing preprocessing statistics and outlier counts.
    """
    df = pd.read_csv(csv_path)
    missing_cols = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_cols:
        raise ValueError(f"Input CSV missing required columns: {missing_cols}")
    logger.info("Loaded %d raw order rows from %s", len(df), csv_path)

    # Parse DD-MM-YYYY dates
    df["Order_Date_dt"] = pd.to_datetime(df["Order Date"], format="%d-%m-%Y")
    df["Ship_Date_dt"] = pd.to_datetime(df["Ship Date"], format="%d-%m-%Y")
    df["Raw_Lead_Days"] = (df["Ship_Date_dt"] - df["Order_Date_dt"]).dt.days
    df["Order_ID_Year"] = df["Order ID"].str.extract(r"^(?:US|CA)-(\d{4})-")[0].astype(int)

    # Identify synthetic multi-year ship-date shift using Same Day mode baseline per Order_ID_Year
    same_day = df[df["Ship Mode"] == "Same Day"]
    year_offsets = (
        same_day.groupby("Order_ID_Year")["Raw_Lead_Days"]
        .agg(lambda s: int(s.mode().iloc[0]))
        .to_dict()
    )
    df["Date_Shift_Offset_Days"] = df["Order_ID_Year"].map(year_offsets)
    df["Lead_Time_Days"] = (df["Raw_Lead_Days"] - df["Date_Shift_Offset_Days"]).clip(lower=0).astype(float)

    # Map current Origin Factory & factory coordinates
    df["Origin_Factory"] = df["Product Name"].map(PRODUCT_FACTORY_MAP)
    if df["Origin_Factory"].isna().any():
        missing = df.loc[df["Origin_Factory"].isna(), "Product Name"].unique().tolist()
        raise ValueError(f"Unmapped products encountered: {missing}")

    df["Factory_Lat"] = df["Origin_Factory"].map(lambda f: FACTORIES[f]["lat"])
    df["Factory_Lon"] = df["Origin_Factory"].map(lambda f: FACTORIES[f]["lon"])

    # Map destination coordinates
    unmapped_states = set(df["State/Province"].unique()) - set(STATE_COORDS.keys())
    if unmapped_states:
        raise ValueError(f"Unmapped states/provinces: {sorted(unmapped_states)}")

    df["Dest_Lat"] = df["State/Province"].map(lambda s: STATE_COORDS[s][0])
    df["Dest_Lon"] = df["State/Province"].map(lambda s: STATE_COORDS[s][1])

    # Distance and spatial deltas
    df["Distance_km"] = haversine_km(
        df["Factory_Lat"].to_numpy(),
        df["Factory_Lon"].to_numpy(),
        df["Dest_Lat"].to_numpy(),
        df["Dest_Lon"].to_numpy(),
    )
    df["Delta_Lat"] = df["Dest_Lat"] - df["Factory_Lat"]
    df["Delta_Lon"] = df["Dest_Lon"] - df["Factory_Lon"]

    # Financial & temporal features
    df["Unit_Price"] = df["Sales"] / df["Units"]
    df["Unit_Cost"] = df["Cost"] / df["Units"]
    df["Unit_Profit"] = df["Gross Profit"] / df["Units"]
    df["Profit_Margin"] = df["Gross Profit"] / df["Sales"]
    df["Order_Month"] = df["Order_Date_dt"].dt.month
    df["Order_Quarter"] = df["Order_Date_dt"].dt.quarter
    df["Order_DayOfWeek"] = df["Order_Date_dt"].dt.day_of_week

    df_raw_enriched = df.copy()

    # Extreme outlier removal using 2.5*IQR bounds on Lead_Time_Days
    # (Preserves high-ticket products like Lickable Wallpaper whose unit price is $20)
    outlier_mask = pd.Series(False, index=df.index)
    outlier_reasons = {}
    for col, k in [("Lead_Time_Days", 2.5), ("Distance_km", 3.0)]:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - k * iqr
        upper = q3 + k * iqr
        col_outliers = (df[col] < lower) | (df[col] > upper)
        outlier_reasons[col] = {
            "count": int(col_outliers.sum()),
            "lower_bound": float(lower),
            "upper_bound": float(upper),
        }
        outlier_mask |= col_outliers

    df_clean = df.loc[~outlier_mask].copy() if remove_outliers else df.copy()

    audit = {
        "raw_rows": int(len(df_raw_enriched)),
        "clean_rows": int(len(df_clean)),
        "outliers_removed": int(outlier_mask.sum()) if remove_outliers else 0,
        "year_offsets": year_offsets,
        "outlier_details": outlier_reasons,
    }
    logger.info(
        "Preprocessing complete: %d raw -> %d clean rows (%d outliers removed)",
        audit["raw_rows"],
        audit["clean_rows"],
        audit["outliers_removed"],
    )
    return df_clean, df_raw_enriched, audit
