"""Scenario simulation engine, profit sensitivity analysis, KPIs, and Top-N optimization."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FACTORIES, OUTPUT_DIR, PRODUCT_FACTORY_MAP
from src.modeling import FEATURE_COLUMNS
from src.preprocessing import haversine_km

# Transparent linehaul transit speed assumptions (km/day) by Ship Mode
SHIP_MODE_SPEED_KM_DAY = {
    "Standard Class": 650.0,
    "Second Class": 900.0,
    "First Class": 1250.0,
    "Same Day": 2000.0,
}

# Freight cost sensitivity ($ per unit per km) and facility transition friction ($ per unit)
FREIGHT_COST_PER_UNIT_KM = 0.00018
TRANSITION_FRICTION_PER_UNIT = 0.05


def simulate_product_factory_scenarios(
    df: pd.DataFrame,
    model_pipeline,
    model_mae: float = 0.79,
    save_outputs: bool = True,
) -> pd.DataFrame:
    """Simulate assigning every (Product, Region, Ship Mode) slice to all 5 candidate factories."""
    work = df.copy()
    work["Baseline_ML_Pred"] = model_pipeline.predict(work[FEATURE_COLUMNS])
    baseline_mean_lt = float(work["Lead_Time_Days"].mean())

    scenario_frames = []
    for cand_factory, info in FACTORIES.items():
        sim = work.copy()
        sim["Candidate_Factory"] = cand_factory
        sim["Is_Current_Factory"] = sim["Origin_Factory"] == cand_factory
        sim["Origin_Factory"] = cand_factory
        sim["Factory_Lat"] = info["lat"]
        sim["Factory_Lon"] = info["lon"]
        sim["Delta_Lat"] = sim["Dest_Lat"] - info["lat"]
        sim["Delta_Lon"] = sim["Dest_Lon"] - info["lon"]
        sim["Cand_Distance_km"] = haversine_km(
            info["lat"], info["lon"], sim["Dest_Lat"].to_numpy(), sim["Dest_Lon"].to_numpy()
        )
        # Keep model input column name consistent
        sim_input = sim.copy()
        sim_input["Distance_km"] = sim_input["Cand_Distance_km"]
        sim["Cand_ML_Pred"] = model_pipeline.predict(sim_input[FEATURE_COLUMNS])

        # Distance-adjusted operational lead time
        dist_delta_km = sim["Cand_Distance_km"] - sim["Distance_km"]
        mode_speed = sim["Ship Mode"].map(SHIP_MODE_SPEED_KM_DAY).fillna(750.0)
        transit_delta_days = dist_delta_km / mode_speed

        sim["Baseline_Sim_Lead_Time"] = sim["Baseline_ML_Pred"].clip(lower=0.0)
        sim["Cand_Sim_Lead_Time"] = np.where(
            sim["Is_Current_Factory"],
            sim["Baseline_Sim_Lead_Time"],
            (sim["Cand_ML_Pred"] + transit_delta_days).clip(lower=0.1),
        )

        # Financial impact & freight sensitivity
        friction = np.where(sim["Is_Current_Factory"], 0.0, TRANSITION_FRICTION_PER_UNIT * sim["Units"])
        freight_delta = dist_delta_km * FREIGHT_COST_PER_UNIT_KM * sim["Units"]
        sim["Profit_Delta"] = np.where(sim["Is_Current_Factory"], 0.0, -(freight_delta + friction))
        sim["Sim_Gross_Profit"] = sim["Gross Profit"] + sim["Profit_Delta"]
        sim["Dist_Delta_km"] = dist_delta_km
        scenario_frames.append(
            sim[
                [
                    "Product Name",
                    "Division",
                    "Region",
                    "Ship Mode",
                    "Origin_Factory",
                    "Candidate_Factory",
                    "Is_Current_Factory",
                    "Units",
                    "Sales",
                    "Gross Profit",
                    "Cost",
                    "Lead_Time_Days",
                    "Distance_km",
                    "Cand_Distance_km",
                    "Dist_Delta_km",
                    "Baseline_ML_Pred",
                    "Cand_ML_Pred",
                    "Baseline_Sim_Lead_Time",
                    "Cand_Sim_Lead_Time",
                    "Profit_Delta",
                    "Sim_Gross_Profit",
                ]
            ].rename(columns={"Origin_Factory": "Assigned_Factory_In_Sim"})
        )

    all_orders_sim = pd.concat(scenario_frames, ignore_index=True)
    all_orders_sim["Current_Factory"] = all_orders_sim["Product Name"].map(PRODUCT_FACTORY_MAP)

    # Aggregate to (Product, Region, Ship Mode, Candidate_Factory)
    agg = (
        all_orders_sim.groupby(
            ["Product Name", "Division", "Current_Factory", "Region", "Ship Mode", "Candidate_Factory", "Is_Current_Factory"],
            as_index=False,
        )
        .agg(
            Orders=("Units", "count"),
            Total_Units=("Units", "sum"),
            Total_Sales=("Sales", "sum"),
            Baseline_Profit=("Gross Profit", "sum"),
            Sim_Profit=("Sim_Gross_Profit", "sum"),
            Profit_Delta=("Profit_Delta", "sum"),
            Actual_Lead_Time=("Lead_Time_Days", "mean"),
            Baseline_Lead_Time=("Baseline_Sim_Lead_Time", "mean"),
            Sim_Lead_Time=("Cand_Sim_Lead_Time", "mean"),
            Baseline_ML_Pred=("Baseline_ML_Pred", "mean"),
            Cand_ML_Pred=("Cand_ML_Pred", "mean"),
            Baseline_Distance_km=("Distance_km", "mean"),
            Cand_Distance_km=("Cand_Distance_km", "mean"),
        )
    )

    agg["Lead_Time_Delta_Days"] = agg["Baseline_Lead_Time"] - agg["Sim_Lead_Time"]
    agg["Lead_Time_Reduction_Pct"] = np.where(
        agg["Baseline_Lead_Time"] > 0,
        (agg["Lead_Time_Delta_Days"] / agg["Baseline_Lead_Time"]) * 100.0,
        0.0,
    )
    agg["Distance_Reduction_Pct"] = np.where(
        agg["Baseline_Distance_km"] > 0,
        ((agg["Baseline_Distance_km"] - agg["Cand_Distance_km"]) / agg["Baseline_Distance_km"]) * 100.0,
        0.0,
    )
    agg["Baseline_Margin_Pct"] = (agg["Baseline_Profit"] / agg["Total_Sales"].clip(lower=1e-6)) * 100.0
    agg["Sim_Margin_Pct"] = (agg["Sim_Profit"] / agg["Total_Sales"].clip(lower=1e-6)) * 100.0
    agg["Profit_Change_Pct"] = (agg["Profit_Delta"] / agg["Baseline_Profit"].abs().clip(lower=1e-6)) * 100.0

    # KPI 2: Profit Impact Stability (0-100)
    downside_penalty = np.maximum(0.0, -agg["Profit_Change_Pct"]) * 3.5
    thin_margin_penalty = np.where(agg["Sim_Margin_Pct"] < 15.0, 20.0, 0.0)
    agg["Profit_Impact_Stability"] = np.clip(100.0 - downside_penalty - thin_margin_penalty, 0.0, 100.0)

    # KPI 3: Scenario Confidence Score (0-100)
    sample_factor = agg["Orders"] / (agg["Orders"] + 15.0)
    model_reliability = max(0.0, min(1.0, 1.0 - (model_mae / max(baseline_mean_lt, 1e-6))))
    agg["Scenario_Confidence_Score"] = np.round((0.65 * sample_factor + 0.35 * model_reliability) * 100.0, 2)

    # Risk Classification
    agg["Risk_Level"] = np.select(
        [
            (agg["Profit_Change_Pct"] < -3.0) | (agg["Sim_Margin_Pct"] < 12.0) | (agg["Orders"] < 5),
            (agg["Profit_Change_Pct"] < 0.0) | (agg["Orders"] < 15),
        ],
        ["High", "Medium"],
        default="Low",
    )

    if save_outputs:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        agg.to_csv(OUTPUT_DIR / "scenario_simulations.csv", index=False)

    return agg


def rank_recommendations(
    sim_df: pd.DataFrame,
    speed_weight: float = 0.60,
    top_n: int = 15,
    include_current: bool = False,
) -> pd.DataFrame:
    """Rank factory reassignment options using configurable Speed vs. Profit priority weight."""
    df = sim_df.copy()
    if not include_current:
        df = df[~df["Is_Current_Factory"]].copy()

    if df.empty:
        return df

    # Aggregate across selected slices by (Product Name, Current_Factory, Candidate_Factory)
    # using order-weighted averages so filtered subsets rank cleanly
    df["_w_base_lt"] = df["Baseline_Lead_Time"] * df["Orders"]
    df["_w_sim_lt"] = df["Sim_Lead_Time"] * df["Orders"]
    df["_w_base_dist"] = df["Baseline_Distance_km"] * df["Orders"]
    df["_w_cand_dist"] = df["Cand_Distance_km"] * df["Orders"]
    df["_w_conf"] = df["Scenario_Confidence_Score"] * df["Orders"]

    grouped = (
        df.groupby(["Product Name", "Division", "Current_Factory", "Candidate_Factory"], as_index=False)
        .agg(
            Orders=("Orders", "sum"),
            Total_Units=("Total_Units", "sum"),
            Total_Sales=("Total_Sales", "sum"),
            Baseline_Profit=("Baseline_Profit", "sum"),
            Sim_Profit=("Sim_Profit", "sum"),
            Profit_Delta=("Profit_Delta", "sum"),
            _w_base_lt=("_w_base_lt", "sum"),
            _w_sim_lt=("_w_sim_lt", "sum"),
            _w_base_dist=("_w_base_dist", "sum"),
            _w_cand_dist=("_w_cand_dist", "sum"),
            _w_conf=("_w_conf", "sum"),
        )
    )

    grouped["Baseline_Lead_Time"] = grouped["_w_base_lt"] / grouped["Orders"]
    grouped["Sim_Lead_Time"] = grouped["_w_sim_lt"] / grouped["Orders"]
    grouped["Baseline_Distance_km"] = grouped["_w_base_dist"] / grouped["Orders"]
    grouped["Cand_Distance_km"] = grouped["_w_cand_dist"] / grouped["Orders"]
    grouped["Scenario_Confidence_Score"] = grouped["_w_conf"] / grouped["Orders"]
    grouped = grouped.drop(columns=["_w_base_lt", "_w_sim_lt", "_w_base_dist", "_w_cand_dist", "_w_conf"])

    grouped["Lead_Time_Delta_Days"] = grouped["Baseline_Lead_Time"] - grouped["Sim_Lead_Time"]
    grouped["Lead_Time_Reduction_Pct"] = (
        grouped["Lead_Time_Delta_Days"] / grouped["Baseline_Lead_Time"].clip(lower=1e-6)
    ) * 100.0
    grouped["Distance_Reduction_Pct"] = (
        (grouped["Baseline_Distance_km"] - grouped["Cand_Distance_km"])
        / grouped["Baseline_Distance_km"].clip(lower=1e-6)
    ) * 100.0
    grouped["Baseline_Margin_Pct"] = (grouped["Baseline_Profit"] / grouped["Total_Sales"].clip(lower=1e-6)) * 100.0
    grouped["Sim_Margin_Pct"] = (grouped["Sim_Profit"] / grouped["Total_Sales"].clip(lower=1e-6)) * 100.0
    grouped["Profit_Change_Pct"] = (grouped["Profit_Delta"] / grouped["Baseline_Profit"].abs().clip(lower=1e-6)) * 100.0

    downside_penalty = np.maximum(0.0, -grouped["Profit_Change_Pct"]) * 3.5
    thin_margin_penalty = np.where(grouped["Sim_Margin_Pct"] < 15.0, 20.0, 0.0)
    grouped["Profit_Impact_Stability"] = np.clip(100.0 - downside_penalty - thin_margin_penalty, 0.0, 100.0)

    grouped["Risk_Level"] = np.select(
        [
            (grouped["Profit_Change_Pct"] < -3.0) | (grouped["Sim_Margin_Pct"] < 12.0) | (grouped["Orders"] < 5),
            (grouped["Profit_Change_Pct"] < 0.0) | (grouped["Orders"] < 15),
        ],
        ["High", "Medium"],
        default="Low",
    )

    # Normalize speed & profit components to [0, 1] for priority-weighted ranking
    def _minmax(s: pd.Series) -> pd.Series:
        span = s.max() - s.min()
        if span <= 1e-9:
            return pd.Series(0.5, index=s.index)
        return (s - s.min()) / span

    speed_norm = _minmax(grouped["Lead_Time_Reduction_Pct"])
    profit_norm = _minmax(grouped["Profit_Change_Pct"])
    risk_penalty = grouped["Risk_Level"].map({"Low": 0.0, "Medium": 0.08, "High": 0.25}).fillna(0.0)

    grouped["Optimization_Score"] = (
        speed_weight * speed_norm + (1.0 - speed_weight) * profit_norm - risk_penalty
    ) * 100.0

    # Best candidate per product
    best_per_product = (
        grouped.sort_values("Optimization_Score", ascending=False)
        .groupby("Product Name", as_index=False)
        .first()
        .sort_values("Optimization_Score", ascending=False)
        .reset_index(drop=True)
    )
    best_per_product["Rank"] = np.arange(1, len(best_per_product) + 1)
    return best_per_product.head(top_n)


def compute_portfolio_kpis(sim_df: pd.DataFrame, speed_weight: float = 0.60) -> dict:
    """Compute the 4 headline KPIs across the active portfolio slice."""
    recs = rank_recommendations(sim_df, speed_weight=speed_weight, top_n=100, include_current=True)
    if recs.empty:
        return {
            "lead_time_reduction_pct": 0.0,
            "profit_impact_stability": 100.0,
            "scenario_confidence_score": 0.0,
            "recommendation_coverage_pct": 0.0,
            "order_coverage_pct": 0.0,
            "total_profit_delta": 0.0,
            "avg_distance_reduction_pct": 0.0,
        }

    # Only adopt reassignments where score improves or lead time/profit improves cleanly
    improved = recs[recs["Lead_Time_Reduction_Pct"] > 0.0]
    total_orders = recs["Orders"].sum()
    if total_orders > 0:
        w_lt_red = float((recs["Lead_Time_Reduction_Pct"] * recs["Orders"]).sum() / total_orders)
        w_dist_red = float((recs["Distance_Reduction_Pct"] * recs["Orders"]).sum() / total_orders)
        w_stab = float((recs["Profit_Impact_Stability"] * recs["Orders"]).sum() / total_orders)
        w_conf = float((recs["Scenario_Confidence_Score"] * recs["Orders"]).sum() / total_orders)
        order_cov = float((improved["Orders"].sum() / total_orders) * 100.0)
    else:
        w_lt_red = w_dist_red = w_stab = w_conf = order_cov = 0.0

    prod_cov = float((len(improved) / max(len(recs), 1)) * 100.0)
    return {
        "lead_time_reduction_pct": round(w_lt_red, 2),
        "profit_impact_stability": round(w_stab, 2),
        "scenario_confidence_score": round(w_conf, 2),
        "recommendation_coverage_pct": round(prod_cov, 2),
        "order_coverage_pct": round(order_cov, 2),
        "total_profit_delta": round(float(recs["Profit_Delta"].sum()), 2),
        "avg_distance_reduction_pct": round(w_dist_red, 2),
    }
