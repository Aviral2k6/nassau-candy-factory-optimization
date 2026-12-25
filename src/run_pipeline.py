"""End-to-end analytical pipeline: preprocessing, EDA, modeling, clustering, simulation, and figures."""

from __future__ import annotations

import json
import logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.clustering import cluster_routes_and_products
from src.config import FIGURES_DIR, OUTPUT_DIR
from src.modeling import train_and_evaluate_models
from src.preprocessing import load_and_prepare_data
from src.simulation import (
    compute_portfolio_kpis,
    rank_recommendations,
    simulate_product_factory_scenarios,
)

sns.set_theme(style="whitegrid", context="talk")


def generate_eda_summary(df_clean: pd.DataFrame, df_raw: pd.DataFrame, audit: dict) -> dict:
    """Compute comprehensive EDA statistics for the research paper and executive summary."""
    summary = {
        "audit": audit,
        "overall": {
            "orders_rows": int(len(df_clean)),
            "unique_order_ids": int(df_clean["Order ID"].nunique()),
            "unique_customers": int(df_clean["Customer ID"].nunique()),
            "unique_products": int(df_clean["Product Name"].nunique()),
            "unique_factories": int(df_clean["Origin_Factory"].nunique()),
            "countries": df_clean["Country/Region"].value_counts().to_dict(),
            "regions": df_clean["Region"].value_counts().to_dict(),
            "divisions": df_clean["Division"].value_counts().to_dict(),
            "ship_modes": df_clean["Ship Mode"].value_counts().to_dict(),
            "total_sales": round(float(df_clean["Sales"].sum()), 2),
            "total_units": int(df_clean["Units"].sum()),
            "total_cost": round(float(df_clean["Cost"].sum()), 2),
            "total_gross_profit": round(float(df_clean["Gross Profit"].sum()), 2),
            "overall_gross_margin_pct": round(
                float(df_clean["Gross Profit"].sum() / df_clean["Sales"].sum() * 100.0), 2
            ),
            "mean_lead_time_days": round(float(df_clean["Lead_Time_Days"].mean()), 3),
            "median_lead_time_days": round(float(df_clean["Lead_Time_Days"].median()), 3),
            "std_lead_time_days": round(float(df_clean["Lead_Time_Days"].std()), 3),
            "mean_distance_km": round(float(df_clean["Distance_km"].mean()), 2),
            "median_distance_km": round(float(df_clean["Distance_km"].median()), 2),
            "corr_distance_lead_time": round(
                float(df_clean[["Distance_km", "Lead_Time_Days"]].corr().iloc[0, 1]), 5
            ),
        },
        "by_factory": (
            df_clean.groupby("Origin_Factory")
            .agg(
                Orders=("Row ID", "count"),
                Total_Units=("Units", "sum"),
                Total_Sales=("Sales", "sum"),
                Total_Profit=("Gross Profit", "sum"),
                Mean_Distance_km=("Distance_km", "mean"),
                Mean_Lead_Time=("Lead_Time_Days", "mean"),
            )
            .assign(Margin_Pct=lambda d: d["Total_Profit"] / d["Total_Sales"] * 100.0)
            .round(2)
            .to_dict(orient="index")
        ),
        "by_region": (
            df_clean.groupby("Region")
            .agg(
                Orders=("Row ID", "count"),
                Total_Sales=("Sales", "sum"),
                Total_Profit=("Gross Profit", "sum"),
                Mean_Distance_km=("Distance_km", "mean"),
                Mean_Lead_Time=("Lead_Time_Days", "mean"),
            )
            .assign(Margin_Pct=lambda d: d["Total_Profit"] / d["Total_Sales"] * 100.0)
            .round(2)
            .to_dict(orient="index")
        ),
        "by_ship_mode": (
            df_clean.groupby("Ship Mode")
            .agg(
                Orders=("Row ID", "count"),
                Mean_Lead_Time=("Lead_Time_Days", "mean"),
                Std_Lead_Time=("Lead_Time_Days", "std"),
                Mean_Distance_km=("Distance_km", "mean"),
            )
            .round(3)
            .to_dict(orient="index")
        ),
        "by_product": (
            df_clean.groupby(["Product Name", "Division", "Origin_Factory"])
            .agg(
                Orders=("Row ID", "count"),
                Units=("Units", "sum"),
                Sales=("Sales", "sum"),
                Gross_Profit=("Gross Profit", "sum"),
                Mean_Distance_km=("Distance_km", "mean"),
                Mean_Lead_Time=("Lead_Time_Days", "mean"),
            )
            .assign(Margin_Pct=lambda d: d["Gross_Profit"] / d["Sales"] * 100.0)
            .round(2)
            .reset_index()
            .to_dict(orient="records")
        ),
    }
    return summary


def generate_figures(
    df_clean: pd.DataFrame,
    model_res: dict,
    cluster_res: dict,
    recs_df: pd.DataFrame,
) -> None:
    """Create publication-grade visual figures for the research paper and executive brief."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Figure 1: Lead Time by Ship Mode and Region
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    order_modes = ["Same Day", "First Class", "Second Class", "Standard Class"]
    sns.boxplot(
        data=df_clean,
        x="Ship Mode",
        y="Lead_Time_Days",
        hue="Ship Mode",
        order=order_modes,
        hue_order=order_modes,
        legend=False,
        ax=axes[0],
        palette="Blues",
    )
    axes[0].set_title("Normalized Lead Time by Ship Mode")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Shipping Lead Time (Days)")
    axes[0].tick_params(axis="x", rotation=15)

    reg_mode = df_clean.groupby(["Region", "Ship Mode"])["Lead_Time_Days"].mean().unstack()[order_modes]
    sns.heatmap(reg_mode, annot=True, fmt=".2f", cmap="YlGnBu", ax=axes[1])
    axes[1].set_title("Mean Lead Time (Days): Region vs. Ship Mode")
    axes[1].set_xlabel("Ship Mode")
    axes[1].set_ylabel("Destination Region")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_lead_time_and_ship_mode.png", dpi=200)
    plt.close(fig)

    # Figure 2: Factory Mean Shipping Distance vs. Gross Margin
    fac_df = (
        df_clean.groupby("Origin_Factory", as_index=False)
        .agg(
            Orders=("Row ID", "count"),
            Mean_Distance_km=("Distance_km", "mean"),
            Mean_Lead_Time=("Lead_Time_Days", "mean"),
            Sales=("Sales", "sum"),
            Profit=("Gross Profit", "sum"),
        )
    )
    fac_df["Margin_Pct"] = fac_df["Profit"] / fac_df["Sales"] * 100.0
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fac_sorted = fac_df.sort_values("Mean_Distance_km", ascending=False)
    sns.barplot(data=fac_sorted, y="Origin_Factory", x="Mean_Distance_km", hue="Origin_Factory", legend=False, ax=axes[0], palette="rocket")
    axes[0].set_title("Average Shipping Distance by Legacy Factory")
    axes[0].set_xlabel("Mean Haversine Distance (km)")
    axes[0].set_ylabel("")

    sns.barplot(data=fac_sorted, y="Origin_Factory", x="Margin_Pct", hue="Origin_Factory", legend=False, ax=axes[1], palette="viridis")
    axes[1].set_title("Gross Profit Margin (%) by Factory")
    axes[1].set_xlabel("Gross Margin (%)")
    axes[1].set_ylabel("")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_factory_distance_and_margin.png", dpi=200)
    plt.close(fig)

    # Figure 3: Model Evaluation Comparison + Feature Importance
    metrics_df = model_res["metrics_df"]
    imp_df = model_res["importances_df"]
    best_name = model_res["best_model_name"]
    best_imp = imp_df[imp_df["model"] == best_name].head(10).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    x = np.arange(len(metrics_df))
    width = 0.32
    axes[0].bar(x - width / 2, metrics_df["Test_RMSE"], width, label="Test RMSE", color="#1f77b4")
    axes[0].bar(x + width / 2, metrics_df["Test_MAE"], width, label="Test MAE", color="#ff7f0e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics_df["Model"], rotation=12)
    axes[0].set_ylabel("Error (Days)")
    axes[0].set_title("Model Error Comparison (RMSE & MAE)")
    axes[0].legend()

    clean_names = best_imp["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
    axes[1].barh(clean_names, best_imp["importance"], color="#2ca02c")
    axes[1].set_title(f"Top 10 Drivers ({best_name})")
    axes[1].set_xlabel("Relative Feature Importance")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_model_comparison.png", dpi=200)
    plt.close(fig)

    # Figure 4: Route & Product Clustering
    route_df = cluster_res["route_df"]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    sns.scatterplot(
        data=route_df,
        x="Mean_Distance_km",
        y="Mean_Lead_Time",
        hue="Cluster_Label",
        size="Orders",
        sizes=(40, 450),
        alpha=0.82,
        palette="Set2",
        ax=ax,
    )
    ax.set_title("Route & Product Clusters (Distance vs. Mean Lead Time)")
    ax.set_xlabel("Mean Shipping Distance (km)")
    ax.set_ylabel("Mean Lead Time (Days)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_route_clusters.png", dpi=200)
    plt.close(fig)

    # Figure 5: Top Reassignment Recommendations (Current vs Recommended Lead Time)
    top_plot = recs_df.head(10).copy()
    top_plot["Short_Label"] = top_plot["Product Name"].str.replace("Wonka Bar - ", "WB: ", regex=False).str.replace("Wonka Bar -", "WB: ", regex=False)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    y_pos = np.arange(len(top_plot))
    axes[0].barh(y_pos - 0.18, top_plot["Baseline_Lead_Time"], 0.35, label="Current Factory", color="#d62728", alpha=0.85)
    axes[0].barh(y_pos + 0.18, top_plot["Sim_Lead_Time"], 0.35, label="Recommended Factory", color="#2ca02c", alpha=0.85)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top_plot["Short_Label"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Expected Lead Time (Days)")
    axes[0].set_title("Top-10 Reassignments: Lead Time Comparison")
    axes[0].legend()

    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in top_plot["Profit_Delta"]]
    axes[1].barh(y_pos, top_plot["Profit_Delta"], color=colors, alpha=0.85)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(top_plot["Short_Label"])
    axes[1].invert_yaxis()
    axes[1].axvline(0, color="black", linewidth=1)
    axes[1].set_xlabel("Simulated Gross Profit Delta ($)")
    axes[1].set_title("Net Profit Impact of Recommended Reassignment")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_simulation_recommendations.png", dpi=200)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger(__name__)
    logger.info("Starting Nassau Candy optimization pipeline")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_clean, df_raw, audit = load_and_prepare_data(remove_outliers=True)
    df_clean.to_csv(OUTPUT_DIR / "clean_orders.csv", index=False)

    eda_summary = generate_eda_summary(df_clean, df_raw, audit)
    with open(OUTPUT_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    model_res = train_and_evaluate_models(df_clean, save_artifacts=True)
    best_mae = float(model_res["metrics_df"].iloc[0]["Test_MAE"])

    cluster_res = cluster_routes_and_products(df_clean, save_outputs=True)

    sim_df = simulate_product_factory_scenarios(
        df_clean, model_res["best_pipeline"], model_mae=best_mae, save_outputs=True
    )
    recs_df = rank_recommendations(sim_df, speed_weight=0.60, top_n=15, include_current=False)
    recs_df.to_csv(OUTPUT_DIR / "top_recommendations.csv", index=False)

    kpis = compute_portfolio_kpis(sim_df, speed_weight=0.60)
    with open(OUTPUT_DIR / "portfolio_kpis.json", "w", encoding="utf-8") as f:
        json.dump(kpis, f, indent=2)

    generate_figures(df_clean, model_res, cluster_res, recs_df)

    print("=== PIPELINE COMPLETE ===")
    print("Audit:", audit)
    print("\nModel Comparison:\n", model_res["metrics_df"].to_string(index=False))
    print(f"\nBest Clustering k={cluster_res['best_k']}, silhouette={cluster_res['best_silhouette']:.4f}")
    print("\nCluster Summary:\n", cluster_res["cluster_summary"].to_string(index=False))
    print("\nTop 10 Reassignment Recommendations:\n", recs_df[["Rank", "Product Name", "Current_Factory", "Candidate_Factory", "Lead_Time_Reduction_Pct", "Distance_Reduction_Pct", "Profit_Delta", "Risk_Level"]].head(10).to_string(index=False))
    print("\nPortfolio KPIs (speed_weight=0.60):", kpis)


if __name__ == "__main__":
    main()
