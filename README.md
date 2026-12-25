# Nassau Candy Distributor — Factory Optimization & Decision Intelligence

End-to-end data science pipeline, interactive Streamlit dashboard, research paper, and government executive summary for optimizing factory-to-product assignments at Nassau Candy Distributor.

## Project Structure

```text
UM E commerce/
├── app.py                              # Live Streamlit analytics & simulation dashboard
├── requirements.txt                    # Python dependencies
├── data/
│   └── Nassau Candy Distributor.csv    # Source order & logistics dataset (10,194 rows)
├── src/
│   ├── config.py                       # Factory coordinates, product mappings, 59 state/province centroids
│   ├── preprocessing.py                # Date-offset audit, Haversine distance, outlier removal
│   ├── modeling.py                     # Linear Regression, Random Forest, Gradient Boosting (RMSE/MAE/R2)
│   ├── clustering.py                   # K-Means route & product clustering
│   ├── simulation.py                   # Counterfactual factory simulation, profit sensitivity, Top-N ranking
│   └── run_pipeline.py                 # Orchestrates full pipeline and generates figures
├── outputs/
│   ├── figures/                        # High-resolution charts for research paper
│   ├── models/                         # Saved best model (.joblib), metrics, feature importances
│   └── *.csv / *.json                  # Clean data, clusters, simulations, KPIs, EDA summary
└── docs/
    ├── Research_Paper.md               # Full technical research paper (EDA, modeling, clustering, recs)
    └── Executive_Summary_Government.md # Policy & stakeholder brief for government audiences
```

## Quick Start

1. **Install dependencies** (if not already installed):
   ```powershell
   python -m pip install -r requirements.txt
   ```
2. **Run the analytical pipeline** (regenerates models, simulations, KPIs, and figures):
   ```powershell
   python -m src.run_pipeline
   ```
3. **Launch the Streamlit dashboard**:
   ```powershell
   streamlit run app.py
   ```
