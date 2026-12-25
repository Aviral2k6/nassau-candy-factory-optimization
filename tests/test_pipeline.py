"""Integration tests for preprocessing, simulation scoring, artifacts, and dashboard syntax."""

from __future__ import annotations

import py_compile
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.config import DATA_PATH, FIGURES_DIR, MODELS_DIR, OUTPUT_DIR, PROJECT_ROOT
from src.preprocessing import load_and_prepare_data
from src.simulation import compute_portfolio_kpis, rank_recommendations


class TestPipelineIntegration(unittest.TestCase):
    def test_load_and_prepare_data_real_dataset(self) -> None:
        df_clean, df_raw, audit = load_and_prepare_data(DATA_PATH, remove_outliers=True)
        self.assertEqual(audit["raw_rows"], 10194)
        self.assertEqual(audit["clean_rows"], 10192)
        self.assertEqual(audit["outliers_removed"], 2)
        self.assertEqual(len(df_raw), 10194)
        self.assertFalse(df_clean[["Lead_Time_Days", "Distance_km", "Origin_Factory"]].isna().any().any())

    def test_schema_validation_rejects_missing_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_csv = Path(tmpdir) / "bad.csv"
            pd.DataFrame({"Order ID": ["US-2024-1"], "Sales": [10.0]}).to_csv(bad_csv, index=False)
            with self.assertRaises(ValueError) as ctx:
                load_and_prepare_data(bad_csv)
            self.assertIn("missing required columns", str(ctx.exception))

    def test_simulation_ranking_and_empty_state(self) -> None:
        sim_df = pd.read_csv(OUTPUT_DIR / "scenario_simulations.csv")
        recs = rank_recommendations(sim_df, speed_weight=0.60, top_n=10)
        self.assertGreater(len(recs), 0)
        self.assertLessEqual(len(recs), 10)

        kpis = compute_portfolio_kpis(sim_df, speed_weight=0.60)
        self.assertGreater(kpis["lead_time_reduction_pct"], 0.0)
        self.assertGreaterEqual(kpis["profit_impact_stability"], 0.0)

        empty_recs = rank_recommendations(sim_df.iloc[0:0], speed_weight=0.60, top_n=10)
        self.assertTrue(empty_recs.empty)
        empty_kpis = compute_portfolio_kpis(sim_df.iloc[0:0], speed_weight=0.60)
        self.assertEqual(empty_kpis["lead_time_reduction_pct"], 0.0)

    def test_expected_artifacts_and_app_compile(self) -> None:
        required_outputs = [
            OUTPUT_DIR / "clean_orders.csv",
            OUTPUT_DIR / "scenario_simulations.csv",
            OUTPUT_DIR / "portfolio_kpis.json",
            OUTPUT_DIR / "eda_summary.json",
            OUTPUT_DIR / "route_clusters.csv",
            OUTPUT_DIR / "cluster_summary.csv",
            MODELS_DIR / "best_lead_time_model.joblib",
            MODELS_DIR / "model_comparison.csv",
            MODELS_DIR / "model_metadata.json",
        ]
        for path in required_outputs:
            self.assertTrue(path.exists(), f"Missing output artifact: {path}")
            self.assertGreater(path.stat().st_size, 0, f"Empty output artifact: {path}")

        figures = list(FIGURES_DIR.glob("*.png"))
        self.assertEqual(len(figures), 5)

        py_compile.compile(str(PROJECT_ROOT / "app.py"), doraise=True)


if __name__ == "__main__":
    unittest.main()
