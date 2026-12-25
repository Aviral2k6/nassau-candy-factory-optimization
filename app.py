"""Nassau Candy Distributor — Factory Optimization & Decision Intelligence Dashboard."""

from __future__ import annotations

import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import FACTORIES, MODELS_DIR, OUTPUT_DIR, PRODUCT_FACTORY_MAP
from src.simulation import compute_portfolio_kpis, rank_recommendations

st.set_page_config(
    page_title="Nassau Candy | Factory Optimization Intelligence",
    page_icon="🍬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle executive & responsive styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 10px;
        padding: 0.75rem 1rem;
    }
    @media (max-width: 768px) {
        .block-container { padding-left: 0.75rem; padding-right: 0.75rem; }
        div[data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: 0.5rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dashboard_data() -> dict:
    """Load precomputed pipeline outputs for fast interactive filtering."""
    clean_df = pd.read_csv(OUTPUT_DIR / "clean_orders.csv")
    sim_df = pd.read_csv(OUTPUT_DIR / "scenario_simulations.csv")
    model_comp = pd.read_csv(MODELS_DIR / "model_comparison.csv")
    feat_imp = pd.read_csv(MODELS_DIR / "feature_importances.csv")
    route_clusters = pd.read_csv(OUTPUT_DIR / "route_clusters.csv")
    cluster_summary = pd.read_csv(OUTPUT_DIR / "cluster_summary.csv")
    slow_routes = pd.read_csv(OUTPUT_DIR / "slow_routes.csv")
    congested = pd.read_csv(OUTPUT_DIR / "congested_region_products.csv")

    with open(OUTPUT_DIR / "eda_summary.json", "r", encoding="utf-8") as f:
        eda_summary = json.load(f)
    with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        model_meta = json.load(f)

    return {
        "clean_df": clean_df,
        "sim_df": sim_df,
        "model_comp": model_comp,
        "feat_imp": feat_imp,
        "route_clusters": route_clusters,
        "cluster_summary": cluster_summary,
        "slow_routes": slow_routes,
        "congested": congested,
        "eda_summary": eda_summary,
        "model_meta": model_meta,
    }


def main() -> None:
    if not (OUTPUT_DIR / "scenario_simulations.csv").exists():
        st.error(
            "Pipeline outputs not found. Please run `python -m src.run_pipeline` first."
        )
        st.stop()

    data = load_dashboard_data()
    clean_df = data["clean_df"]
    sim_df = data["sim_df"]
    model_comp = data["model_comp"]
    feat_imp = data["feat_imp"]
    route_clusters = data["route_clusters"]
    cluster_summary = data["cluster_summary"]
    slow_routes = data["slow_routes"]
    congested = data["congested"]
    eda_summary = data["eda_summary"]
    model_meta = data["model_meta"]

    # Sidebar Controls (User Capabilities)
    st.sidebar.title("Control Panel")
    st.sidebar.caption("Configure optimization slice & priority")

    all_products = sorted(sim_df["Product Name"].unique().tolist())
    selected_product = st.sidebar.selectbox(
        "Product Selector",
        options=all_products,
        index=all_products.index("Wonka Bar - Milk Chocolate")
        if "Wonka Bar - Milk Chocolate" in all_products
        else 0,
    )

    all_regions = sorted(sim_df["Region"].unique().tolist())
    selected_regions = st.sidebar.multiselect(
        "Region Selector",
        options=all_regions,
        default=all_regions,
    )

    all_modes = sorted(sim_df["Ship Mode"].unique().tolist())
    selected_modes = st.sidebar.multiselect(
        "Ship Mode Filter",
        options=all_modes,
        default=all_modes,
    )

    speed_weight = st.sidebar.slider(
        "Optimization Priority (Profit <-> Speed)",
        min_value=0.0,
        max_value=1.0,
        value=0.60,
        step=0.05,
        help="0.0 prioritizes Profit Safety; 1.0 prioritizes Lead Time Reduction.",
    )
    top_n = st.sidebar.slider("Top-N Recommendations", min_value=5, max_value=15, value=10)

    if not selected_regions or not selected_modes:
        st.warning("Select at least one Region and one Ship Mode in the sidebar.")
        st.stop()

    # Filter simulation & order data by Region and Ship Mode
    filtered_sim = sim_df[
        sim_df["Region"].isin(selected_regions) & sim_df["Ship Mode"].isin(selected_modes)
    ].copy()
    filtered_orders = clean_df[
        clean_df["Region"].isin(selected_regions) & clean_df["Ship Mode"].isin(selected_modes)
    ].copy()

    kpis = compute_portfolio_kpis(filtered_sim, speed_weight=speed_weight)
    recs_df = rank_recommendations(filtered_sim, speed_weight=speed_weight, top_n=top_n, include_current=False)

    # Header
    st.title("Nassau Candy Distributor — Factory Optimization & Decision Intelligence")
    st.markdown(
        f"Interactive simulation & recommendation engine across **{len(filtered_orders):,}** orders "
        f"(Best Predictive Model: **{model_meta['best_model']}**, Test R² = **{model_comp.iloc[0]['Test_R2']:.3f}**, "
        f"Speed Weight = **{int(speed_weight * 100)}%** / Profit Weight = **{int((1 - speed_weight) * 100)}%**)."
    )

    # Top 4 KPIs (Explicitly from Problem Specification)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Lead Time Reduction (%)",
        f"{kpis['lead_time_reduction_pct']:.2f}%",
        delta=f"-{kpis['avg_distance_reduction_pct']:.1f}% avg distance",
    )
    c2.metric(
        "Profit Impact Stability",
        f"{kpis['profit_impact_stability']:.1f} / 100",
        delta=f"${kpis['total_profit_delta']:+,.2f} net profit",
    )
    c3.metric(
        "Scenario Confidence Score",
        f"{kpis['scenario_confidence_score']:.1f} / 100",
        delta=f"{model_meta['best_model'].split()[0]} reliability",
    )
    c4.metric(
        "Recommendation Coverage",
        f"{kpis['recommendation_coverage_pct']:.1f}% SKUs",
        delta=f"{kpis['order_coverage_pct']:.1f}% order volume",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Factory Optimization Simulator",
            "2. What-If Scenario Analysis",
            "3. Recommendation Dashboard",
            "4. Risk & Impact Panel",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Factory Optimization Simulator
    # ------------------------------------------------------------------
    with tab1:
        st.subheader(f"Factory Performance Simulation: {selected_product}")
        prod_sim = filtered_sim[filtered_sim["Product Name"] == selected_product].copy()

        if prod_sim.empty:
            st.info("No orders match the current Region / Ship Mode filters for this product.")
        else:
            current_fac = PRODUCT_FACTORY_MAP[selected_product]
            prod_ranked = rank_recommendations(
                prod_sim, speed_weight=speed_weight, top_n=5, include_current=True
            )
            # rank_recommendations groups to best per product; build full 5-factory comparison
            prod_sim["_w_base_lt"] = prod_sim["Baseline_Lead_Time"] * prod_sim["Orders"]
            prod_sim["_w_sim_lt"] = prod_sim["Sim_Lead_Time"] * prod_sim["Orders"]
            prod_sim["_w_base_d"] = prod_sim["Baseline_Distance_km"] * prod_sim["Orders"]
            prod_sim["_w_cand_d"] = prod_sim["Cand_Distance_km"] * prod_sim["Orders"]
            prod_sim["_w_conf"] = prod_sim["Scenario_Confidence_Score"] * prod_sim["Orders"]

            fac_comp = (
                prod_sim.groupby(["Candidate_Factory", "Is_Current_Factory"], as_index=False)
                .agg(
                    Orders=("Orders", "sum"),
                    Units=("Total_Units", "sum"),
                    Sales=("Total_Sales", "sum"),
                    Baseline_Profit=("Baseline_Profit", "sum"),
                    Sim_Profit=("Sim_Profit", "sum"),
                    Profit_Delta=("Profit_Delta", "sum"),
                    _w_base_lt=("_w_base_lt", "sum"),
                    _w_sim_lt=("_w_sim_lt", "sum"),
                    _w_base_d=("_w_base_d", "sum"),
                    _w_cand_d=("_w_cand_d", "sum"),
                    _w_conf=("_w_conf", "sum"),
                )
            )
            fac_comp["Baseline_Lead_Time"] = fac_comp["_w_base_lt"] / fac_comp["Orders"]
            fac_comp["Predicted_Lead_Time"] = fac_comp["_w_sim_lt"] / fac_comp["Orders"]
            fac_comp["Mean_Distance_km"] = fac_comp["_w_cand_d"] / fac_comp["Orders"]
            fac_comp["Confidence_Score"] = fac_comp["_w_conf"] / fac_comp["Orders"]
            fac_comp["Lead_Time_Reduction_Pct"] = (
                (fac_comp["Baseline_Lead_Time"] - fac_comp["Predicted_Lead_Time"])
                / fac_comp["Baseline_Lead_Time"].clip(lower=1e-6)
                * 100.0
            )
            fac_comp["Profit_Change_Pct"] = (
                fac_comp["Profit_Delta"] / fac_comp["Baseline_Profit"].abs().clip(lower=1e-6) * 100.0
            )
            fac_comp["Status"] = fac_comp["Is_Current_Factory"].map(
                {True: "Current Legacy Factory", False: "Alternate Candidate"}
            )
            fac_comp = fac_comp.sort_values("Predicted_Lead_Time").reset_index(drop=True)

            m1, m2, m3, m4 = st.columns(4)
            cur_rows = fac_comp[fac_comp["Is_Current_Factory"]]
            cur_row = cur_rows.iloc[0] if not cur_rows.empty else fac_comp.iloc[0]
            best_alt = fac_comp.iloc[0]
            m1.metric("Current Factory", current_fac)
            m2.metric("Current Avg Distance", f"{cur_row['Mean_Distance_km']:,.0f} km")
            m3.metric("Best Factory (Speed)", best_alt["Candidate_Factory"])
            m4.metric(
                "Best Lead Time Gain",
                f"{best_alt['Lead_Time_Reduction_Pct']:+.2f}%",
                delta=f"${best_alt['Profit_Delta']:+.2f} profit",
            )

            col_left, col_right = st.columns(2)
            with col_left:
                fig_lt = px.bar(
                    fac_comp,
                    x="Candidate_Factory",
                    y="Predicted_Lead_Time",
                    color="Status",
                    text=fac_comp["Predicted_Lead_Time"].round(2),
                    title="Predicted Shipping Lead Time Across Factories (Days)",
                    color_discrete_map={
                        "Current Legacy Factory": "#d62728",
                        "Alternate Candidate": "#1f77b4",
                    },
                )
                fig_lt.update_layout(xaxis_title="", yaxis_title="Expected Lead Time (Days)")
                st.plotly_chart(fig_lt, width="stretch")

            with col_right:
                fig_dist = px.scatter(
                    fac_comp,
                    x="Mean_Distance_km",
                    y="Predicted_Lead_Time",
                    size="Orders",
                    color="Status",
                    text="Candidate_Factory",
                    title="Distance vs. Expected Lead Time Trade-off",
                    color_discrete_map={
                        "Current Legacy Factory": "#d62728",
                        "Alternate Candidate": "#2ca02c",
                    },
                )
                fig_dist.update_traces(textposition="top center")
                fig_dist.update_layout(
                    xaxis_title="Mean Shipping Distance (km)",
                    yaxis_title="Expected Lead Time (Days)",
                )
                st.plotly_chart(fig_dist, width="stretch")

            # Geospatial Factory & Customer Map
            st.markdown("#### Factory Network & Customer Order Footprint")
            prod_orders = filtered_orders[filtered_orders["Product Name"] == selected_product]
            dest_agg = (
                prod_orders.groupby(["State/Province", "Region", "Dest_Lat", "Dest_Lon"], as_index=False)
                .agg(Orders=("Row ID", "count"), Sales=("Sales", "sum"), Mean_LT=("Lead_Time_Days", "mean"))
            )
            fac_map_df = pd.DataFrame(
                [
                    {
                        "Name": f,
                        "Lat": info["lat"],
                        "Lon": info["lon"],
                        "Role": "Current Factory"
                        if f == current_fac
                        else ("Best Speed Candidate" if f == best_alt["Candidate_Factory"] else "Factory"),
                    }
                    for f, info in FACTORIES.items()
                ]
            )
            fig_map = go.Figure()
            fig_map.add_trace(
                go.Scattergeo(
                    lon=dest_agg["Dest_Lon"],
                    lat=dest_agg["Dest_Lat"],
                    text=dest_agg["State/Province"] + " (" + dest_agg["Orders"].astype(str) + " orders)",
                    marker=dict(
                        size=dest_agg["Orders"].clip(lower=4, upper=40) * 0.7 + 5,
                        color=dest_agg["Mean_LT"],
                        colorscale="YlOrRd",
                        colorbar_title="Mean LT (d)",
                        opacity=0.72,
                    ),
                    name="Customer States/Provinces",
                )
            )
            role_colors = {"Current Factory": "red", "Best Speed Candidate": "green", "Factory": "blue"}
            for role, grp in fac_map_df.groupby("Role"):
                fig_map.add_trace(
                    go.Scattergeo(
                        lon=grp["Lon"],
                        lat=grp["Lat"],
                        text=grp["Name"] + " (" + role + ")",
                        mode="markers+text",
                        textposition="top center",
                        marker=dict(size=14, symbol="star", color=role_colors[role], line=dict(width=1, color="black")),
                        name=role,
                    )
                )
            fig_map.update_geos(scope="north america", showland=True, landcolor="rgb(243, 243, 243)")
            fig_map.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_map, width="stretch")

            st.dataframe(
                fac_comp[
                    [
                        "Candidate_Factory",
                        "Status",
                        "Orders",
                        "Mean_Distance_km",
                        "Predicted_Lead_Time",
                        "Lead_Time_Reduction_Pct",
                        "Sim_Profit",
                        "Profit_Delta",
                        "Confidence_Score",
                    ]
                ].round(2),
                width="stretch",
                hide_index=True,
            )

    # ------------------------------------------------------------------
    # TAB 2: What-If Scenario Analysis
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("What-If Scenario Analysis: Current vs. Recommended")
        if recs_df.empty:
            st.info("No reassignment scenarios available for the current filters.")
        else:
            compare_df = recs_df.copy()
            compare_melted = compare_df.melt(
                id_vars=["Product Name", "Current_Factory", "Candidate_Factory"],
                value_vars=["Baseline_Lead_Time", "Sim_Lead_Time"],
                var_name="Scenario",
                value_name="Lead_Time_Days",
            )
            compare_melted["Scenario"] = compare_melted["Scenario"].map(
                {"Baseline_Lead_Time": "Current Assignment", "Sim_Lead_Time": "Recommended Assignment"}
            )
            fig_whatif = px.bar(
                compare_melted,
                x="Product Name",
                y="Lead_Time_Days",
                color="Scenario",
                barmode="group",
                title="Current vs. Recommended Expected Lead Time Across Top Products",
                color_discrete_map={
                    "Current Assignment": "#ef553b",
                    "Recommended Assignment": "#00cc96",
                },
            )
            fig_whatif.update_layout(xaxis_tickangle=-25, xaxis_title="", yaxis_title="Expected Lead Time (Days)")
            st.plotly_chart(fig_whatif, width="stretch")

            # Regional Optimal Factory Breakdown for Selected Product
            st.markdown(f"#### Regional Best-Factory Split for `{selected_product}`")
            prod_reg_sim = filtered_sim[filtered_sim["Product Name"] == selected_product].copy()
            if not prod_reg_sim.empty:
                reg_rows = []
                for reg in sorted(prod_reg_sim["Region"].unique()):
                    reg_slice = prod_reg_sim[prod_reg_sim["Region"] == reg]
                    best_reg = rank_recommendations(reg_slice, speed_weight=speed_weight, top_n=1, include_current=True)
                    if not best_reg.empty:
                        r = best_reg.iloc[0]
                        reg_rows.append(
                            {
                                "Region": reg,
                                "Current_Factory": r["Current_Factory"],
                                "Optimal_Regional_Factory": r["Candidate_Factory"],
                                "Orders": int(r["Orders"]),
                                "Baseline_LT_Days": round(r["Baseline_Lead_Time"], 2),
                                "Optimal_LT_Days": round(r["Sim_Lead_Time"], 2),
                                "LT_Reduction_Pct": round(r["Lead_Time_Reduction_Pct"], 2),
                                "Distance_Reduction_Pct": round(r["Distance_Reduction_Pct"], 2),
                                "Profit_Delta_$": round(r["Profit_Delta"], 2),
                            }
                        )
                st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: Recommendation Dashboard
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Ranked Factory Reassignment Recommendations")
        if not recs_df.empty:
            display_cols = [
                "Rank",
                "Product Name",
                "Division",
                "Current_Factory",
                "Candidate_Factory",
                "Orders",
                "Lead_Time_Reduction_Pct",
                "Distance_Reduction_Pct",
                "Profit_Delta",
                "Profit_Impact_Stability",
                "Scenario_Confidence_Score",
                "Risk_Level",
                "Optimization_Score",
            ]
            st.dataframe(recs_df[display_cols].round(2), width="stretch", hide_index=True)

            fig_gains = px.scatter(
                recs_df,
                x="Lead_Time_Reduction_Pct",
                y="Profit_Change_Pct",
                size="Orders",
                color="Risk_Level",
                hover_name="Product Name",
                hover_data=["Current_Factory", "Candidate_Factory", "Profit_Delta"],
                title="Efficiency Gain vs. Profit Change (%) by Recommendation",
                color_discrete_map={"Low": "#2ca02c", "Medium": "#ff7f0e", "High": "#d62728"},
            )
            fig_gains.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_gains.add_vline(x=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig_gains, width="stretch")
        else:
            st.info("No reassignment recommendations match the current Region / Ship Mode filters.")

        st.markdown("#### Route & Product Clustering Insights (K-Means)")
        c_left, c_right = st.columns([1.2, 1.0])
        with c_left:
            fig_clust = px.scatter(
                route_clusters,
                x="Mean_Distance_km",
                y="Mean_Lead_Time",
                color="Cluster_Label",
                size="Orders",
                hover_name="Product Name",
                hover_data=["Origin_Factory", "Region", "Slow_Order_Rate", "Profit_Margin"],
                title="Route Performance Clusters (Distance vs. Mean Lead Time)",
            )
            st.plotly_chart(fig_clust, width="stretch")
        with c_right:
            st.dataframe(
                cluster_summary[
                    ["Cluster_Label", "Routes", "Total_Orders", "Mean_Lead_Time", "Mean_Distance_km", "Profit_Margin"]
                ].round(3),
                width="stretch",
                hide_index=True,
            )
            st.markdown("**Top Congested Region–Product Combinations**")
            st.dataframe(
                congested[["Region", "Product Name", "Origin_Factory", "Orders", "Mean_Lead_Time", "Mean_Distance_km", "Congestion_Index"]]
                .head(8)
                .round(2),
                width="stretch",
                hide_index=True,
            )

    # ------------------------------------------------------------------
    # TAB 4: Risk & Impact Panel
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Risk Alerts, Margin Sensitivity & Model Diagnostics")

        # Profit Impact Alerts & High-Risk Warnings
        all_recs = rank_recommendations(filtered_sim, speed_weight=speed_weight, top_n=50, include_current=False)
        high_risk = all_recs[all_recs["Risk_Level"] == "High"] if not all_recs.empty else pd.DataFrame()
        neg_profit = all_recs[all_recs["Profit_Delta"] < 0] if not all_recs.empty else pd.DataFrame()
        thin_margin = all_recs[all_recs["Sim_Margin_Pct"] < 15.0] if not all_recs.empty else pd.DataFrame()

        a1, a2, a3 = st.columns(3)
        a1.metric("High-Risk Reassignments", len(high_risk))
        a2.metric("Negative Profit Scenarios", len(neg_profit))
        a3.metric("Thin-Margin (<15%) Alerts", len(thin_margin))

        if high_risk.empty and neg_profit.empty and thin_margin.empty:
            st.success("No high-risk, negative-profit, or thin-margin alerts under the current filters.")
        if not thin_margin.empty:
            st.warning(
                "Margin Erosion Alert: Products with thin baseline gross margins (such as Kazookles at ~7.7% margin) "
                "have minimal buffer against facility transition costs and freight fluctuations."
            )
        if not high_risk.empty:
            st.error(
                f"Low-Volume / High-Risk Warning: {len(high_risk)} product recommendations have small sample support (<5 orders) "
                "or thin margins and require pilot validation before full reassignment."
            )
            st.dataframe(
                high_risk[
                    ["Product Name", "Current_Factory", "Candidate_Factory", "Orders", "Sim_Margin_Pct", "Profit_Delta", "Scenario_Confidence_Score", "Risk_Level"]
                ].round(2),
                width="stretch",
                hide_index=True,
            )

        # Capacity Concentration Check
        if not recs_df.empty:
            st.markdown("#### Factory Load Concentration Under Full Reassignment")
            load_df = recs_df.groupby("Candidate_Factory", as_index=False)["Orders"].sum()
            fig_load = px.pie(
                load_df,
                names="Candidate_Factory",
                values="Orders",
                title="Simulated Order Share by Recommended Factory (Highlights Capacity Concentration Risk)",
                hole=0.4,
            )
            st.plotly_chart(fig_load, width="stretch")
        else:
            st.info("Select at least one active reassignment slice to view factory load concentration.")

        # Predictive Model Comparison & Data Audit
        st.markdown("#### Predictive Model Evaluation & Feature Drivers")
        m_left, m_right = st.columns(2)
        with m_left:
            st.dataframe(model_comp.round(4), width="stretch", hide_index=True)
            st.info(
                f"Data Audit: Normalized synthetic multi-year ship-date offsets (`{eda_summary['audit']['year_offsets']}`) "
                f"using Same-Day baselines and removed `{eda_summary['audit']['outliers_removed']}` extreme lead-time outliers "
                f"(`> 10` days) from `{eda_summary['audit']['raw_rows']:,}` raw rows."
            )
        with m_right:
            best_imp = feat_imp[feat_imp["model"] == model_meta["best_model"]].head(10).copy()
            best_imp["feature"] = best_imp["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
            fig_imp = px.bar(
                best_imp.iloc[::-1],
                x="importance",
                y="feature",
                orientation="h",
                title=f"Top 10 Features ({model_meta['best_model']})",
            )
            st.plotly_chart(fig_imp, width="stretch")


if __name__ == "__main__":
    main()
