"""Route and product clustering to identify slow routes and congested region-product pairs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import OUTPUT_DIR


def cluster_routes_and_products(df: pd.DataFrame, save_outputs: bool = True) -> dict:
    """Cluster (Origin_Factory, Region, Product Name) routes by operational and financial performance."""
    route_df = (
        df.groupby(["Origin_Factory", "Region", "Product Name", "Division"], as_index=False)
        .agg(
            Orders=("Row ID", "count"),
            Total_Units=("Units", "sum"),
            Total_Sales=("Sales", "sum"),
            Total_Profit=("Gross Profit", "sum"),
            Mean_Lead_Time=("Lead_Time_Days", "mean"),
            Std_Lead_Time=("Lead_Time_Days", "std"),
            Mean_Distance_km=("Distance_km", "mean"),
            Slow_Order_Rate=("Lead_Time_Days", lambda s: float((s >= 5.0).mean())),
        )
    )
    route_df["Std_Lead_Time"] = route_df["Std_Lead_Time"].fillna(0.0)
    route_df["Profit_Margin"] = route_df["Total_Profit"] / route_df["Total_Sales"].clip(lower=1e-6)

    cluster_features = [
        "Mean_Lead_Time",
        "Std_Lead_Time",
        "Mean_Distance_km",
        "Slow_Order_Rate",
        "Orders",
        "Profit_Margin",
    ]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(route_df[cluster_features])

    # Evaluate k=2..6 by silhouette score
    sil_records = []
    best_k = 4
    best_sil = -1.0
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = km.fit_predict(X_scaled)
        score = float(silhouette_score(X_scaled, labels))
        sil_records.append({"k": k, "silhouette_score": score, "inertia": float(km.inertia_)})
        if score > best_sil:
            best_sil = score
            best_k = k

    # Fit final KMeans (prefer 3-4 interpretable clusters if very close, otherwise best silhouette)
    final_k = best_k
    km_final = KMeans(n_clusters=final_k, n_init=20, random_state=42)
    route_df["Cluster_ID"] = km_final.fit_predict(X_scaled)

    # Rank clusters by composite inefficiency (high lead time + high distance + slow rate)
    cluster_summary = (
        route_df.groupby("Cluster_ID", as_index=False)
        .agg(
            Routes=("Product Name", "count"),
            Total_Orders=("Orders", "sum"),
            Mean_Lead_Time=("Mean_Lead_Time", "mean"),
            Mean_Distance_km=("Mean_Distance_km", "mean"),
            Slow_Order_Rate=("Slow_Order_Rate", "mean"),
            Profit_Margin=("Profit_Margin", "mean"),
        )
    )
    cluster_summary["Bottleneck_Score"] = (
        cluster_summary["Mean_Lead_Time"].rank(pct=True) * 0.45
        + cluster_summary["Mean_Distance_km"].rank(pct=True) * 0.35
        + cluster_summary["Slow_Order_Rate"].rank(pct=True) * 0.20
    )
    cluster_summary = cluster_summary.sort_values("Bottleneck_Score", ascending=False).reset_index(drop=True)

    # Assign meaningful human-readable cluster names
    label_palette = [
        "Consistently Slow & Long-Haul",
        "Congested / High-Friction",
        "Moderate Regional Balanced",
        "Fast / Margin-Efficient Core",
        "Niche Low-Volume",
        "Fast / Low-Delay Express",
    ]
    id_to_label = {}
    for rank_idx, row in cluster_summary.iterrows():
        cid = int(row["Cluster_ID"])
        if row["Profit_Margin"] < 0.25 and rank_idx > 0:
            id_to_label[cid] = "Margin-Vulnerable Routes"
        else:
            id_to_label[cid] = label_palette[min(rank_idx, len(label_palette) - 1)]

    route_df["Cluster_Label"] = route_df["Cluster_ID"].map(id_to_label)
    cluster_summary["Cluster_Label"] = cluster_summary["Cluster_ID"].map(id_to_label)

    # Identify consistently slow routes (>= 10 orders or top quartile lead time + >=1800 km)
    lt_p75 = route_df["Mean_Lead_Time"].quantile(0.75)
    slow_routes = route_df[
        (route_df["Mean_Lead_Time"] >= lt_p75) | (route_df["Slow_Order_Rate"] >= 0.45)
    ].sort_values(["Mean_Lead_Time", "Mean_Distance_km"], ascending=False)

    # Congested region-product combinations (high volume + above-median lead time or distance)
    reg_prod = (
        df.groupby(["Region", "Product Name", "Origin_Factory"], as_index=False)
        .agg(
            Orders=("Row ID", "count"),
            Units=("Units", "sum"),
            Mean_Lead_Time=("Lead_Time_Days", "mean"),
            Mean_Distance_km=("Distance_km", "mean"),
            Slow_Order_Rate=("Lead_Time_Days", lambda s: float((s >= 5.0).mean())),
            Total_Profit=("Gross Profit", "sum"),
            Total_Sales=("Sales", "sum"),
        )
    )
    reg_prod["Profit_Margin"] = reg_prod["Total_Profit"] / reg_prod["Total_Sales"].clip(lower=1e-6)
    reg_prod["Congestion_Index"] = (
        reg_prod["Orders"].rank(pct=True) * 0.40
        + reg_prod["Mean_Lead_Time"].rank(pct=True) * 0.35
        + reg_prod["Mean_Distance_km"].rank(pct=True) * 0.25
    )
    congested_combos = reg_prod.sort_values("Congestion_Index", ascending=False).reset_index(drop=True)

    sil_df = pd.DataFrame(sil_records)

    if save_outputs:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        route_df.to_csv(OUTPUT_DIR / "route_clusters.csv", index=False)
        cluster_summary.to_csv(OUTPUT_DIR / "cluster_summary.csv", index=False)
        slow_routes.to_csv(OUTPUT_DIR / "slow_routes.csv", index=False)
        congested_combos.to_csv(OUTPUT_DIR / "congested_region_products.csv", index=False)
        sil_df.to_csv(OUTPUT_DIR / "clustering_silhouette.csv", index=False)

    return {
        "route_df": route_df,
        "cluster_summary": cluster_summary,
        "slow_routes": slow_routes,
        "congested_combos": congested_combos,
        "silhouette_df": sil_df,
        "best_k": final_k,
        "best_silhouette": best_sil,
    }
