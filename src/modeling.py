"""Predictive modeling pipeline: preprocessing, encoding, model training, and evaluation."""

from __future__ import annotations

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import MODELS_DIR

CATEGORICAL_FEATURES = ["Product Name", "Origin_Factory", "Region", "Ship Mode"]
NUMERICAL_FEATURES = [
    "Distance_km",
    "Factory_Lat",
    "Factory_Lon",
    "Dest_Lat",
    "Dest_Lon",
    "Delta_Lat",
    "Delta_Lon",
    "Units",
    "Sales",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET_COLUMN = "Lead_Time_Days"


def build_preprocessor() -> ColumnTransformer:
    """Create the normalization and categorical encoding transformer."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def _extract_feature_importance(pipeline: Pipeline, model_name: str) -> pd.DataFrame:
    """Extract feature importance or standardized coefficient magnitudes for interpretability."""
    pre: ColumnTransformer = pipeline.named_steps["pre"]
    model = pipeline.named_steps["model"]
    feature_names = pre.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
    else:
        importances = np.zeros(len(feature_names))

    imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    imp_df["feature_group"] = imp_df["feature"].apply(
        lambda x: x.split("__", 1)[1].split("_")[0] if "__" in x else x
    )
    imp_df = imp_df.sort_values("importance", ascending=False).reset_index(drop=True)
    imp_df["model"] = model_name
    return imp_df


def train_and_evaluate_models(df: pd.DataFrame, save_artifacts: bool = True) -> dict:
    """Train Linear Regression, Random Forest, and Gradient Boosting models and compare metrics."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    pipelines = {}
    importance_frames = []

    for name, estimator in candidates.items():
        pipe = Pipeline([("pre", build_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)

        y_pred_train = pipe.predict(X_train)
        y_pred_test = pipe.predict(X_test)

        cv_scores = cross_validate(
            Pipeline([("pre", build_preprocessor()), ("model", estimator)]),
            X,
            y,
            cv=cv,
            scoring=("neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"),
            n_jobs=-1,
        )

        metrics = {
            "Model": name,
            "Train_RMSE": float(np.sqrt(mean_squared_error(y_train, y_pred_train))),
            "Test_RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred_test))),
            "Test_MAE": float(mean_absolute_error(y_test, y_pred_test)),
            "Test_R2": float(r2_score(y_test, y_pred_test)),
            "CV_RMSE_Mean": float(-cv_scores["test_neg_root_mean_squared_error"].mean()),
            "CV_RMSE_Std": float(cv_scores["test_neg_root_mean_squared_error"].std()),
            "CV_MAE_Mean": float(-cv_scores["test_neg_mean_absolute_error"].mean()),
            "CV_R2_Mean": float(cv_scores["test_r2"].mean()),
        }
        results.append(metrics)
        pipelines[name] = pipe
        importance_frames.append(_extract_feature_importance(pipe, name))

    metrics_df = pd.DataFrame(results).sort_values("Test_RMSE").reset_index(drop=True)
    best_model_name = metrics_df.iloc[0]["Model"]

    # Refit best model on full clean dataset for deployment/simulation while keeping test-set metrics
    best_estimator = candidates[best_model_name]
    best_full_pipeline = Pipeline([("pre", build_preprocessor()), ("model", best_estimator)])
    best_full_pipeline.fit(X, y)

    importances_df = pd.concat(importance_frames, ignore_index=True)

    # Generate test predictions table for residual diagnostics
    test_diag = X_test.copy()
    test_diag["Actual_Lead_Time"] = y_test.to_numpy()
    for name, pipe in pipelines.items():
        test_diag[f"Pred_{name}"] = pipe.predict(X_test)

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_full_pipeline, MODELS_DIR / "best_lead_time_model.joblib")
        metrics_df.to_csv(MODELS_DIR / "model_comparison.csv", index=False)
        importances_df.to_csv(MODELS_DIR / "feature_importances.csv", index=False)
        test_diag.to_csv(MODELS_DIR / "test_predictions.csv", index=False)
        with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "best_model": best_model_name,
                    "n_train": int(len(X_train)),
                    "n_test": int(len(X_test)),
                    "categorical_features": CATEGORICAL_FEATURES,
                    "numerical_features": NUMERICAL_FEATURES,
                },
                f,
                indent=2,
            )

    return {
        "best_model_name": best_model_name,
        "best_pipeline": best_full_pipeline,
        "split_pipelines": pipelines,
        "metrics_df": metrics_df,
        "importances_df": importances_df,
        "test_diagnostics": test_diag,
    }
