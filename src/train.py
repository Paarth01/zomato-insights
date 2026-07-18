"""
Trains a restaurant rating prediction model on the processed Zomato dataset.

Compares a linear baseline against Random Forest and XGBoost regressors, reports
RMSE/MAE/R2 on a held-out test set, and saves the best model + feature list to
src/models/ for the API to load.

Usage:
    python -m src.train --input data/processed/zomato_processed.csv --output src/models/
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

TARGET = "rate"

# Feature set: structured signals only (no raw text). avg_review_rating/review_count
# come from parsing individual review scores in reviews_list - a real signal distinct
# from the aggregate `rate` column (correlation ~0.48, not a leaky duplicate), so it's
# kept in. If you want a version of the model that predicts rating purely from
# "would-be-known-before-any-reviews-exist" features, drop those two columns.
CUISINE_COLS_PREFIX = "cuisine_"


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    # cuisine_count is a standalone numeric feature (listed in base_cols below), not
    # one of the multi-hot cuisine_* indicator columns, so it's excluded here to avoid
    # it appearing twice in the final feature list.
    cuisine_cols = [
        c for c in df.columns if c.startswith(CUISINE_COLS_PREFIX) and c != "cuisine_count"
    ]
    base_cols = [
        "online_order",
        "book_table",
        "votes",
        "approx_cost_for_two",
        "location_freq_encoded",
        "rest_type_freq_encoded",
        "cuisine_count",
        "has_dish_liked",
        "review_count",
        "avg_review_rating",
    ]
    return base_cols + cuisine_cols


def load_processed_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    logger.info("Loaded processed data: %d rows", len(df))
    return df


def prepare_xy(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    df = df.dropna(subset=[TARGET]).copy()
    X = df[feature_cols].copy()
    # Median-impute remaining feature gaps (approx_cost has ~350 missing,
    # avg_review_rating is NaN for restaurants with zero parsed reviews)
    for col in X.columns:
        if X[col].isna().any():
            X[col] = X[col].fillna(X[col].median())
    y = df[TARGET]
    logger.info("Prepared X %s, y %s (dropped %d rows with missing target)", X.shape, y.shape, len(df) - len(y))
    return X, y


def evaluate(model, X_test, y_test, name: str) -> dict:
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    logger.info("[%s] RMSE=%.4f  MAE=%.4f  R2=%.4f", name, rmse, mae, r2)
    return {"model": name, "rmse": rmse, "mae": mae, "r2": r2}


def train_and_compare(X_train, X_test, y_train, y_test) -> tuple[dict, object, str]:
    """Trains all candidate models, returns (results, best_model, best_model_name)."""
    results = []

    linreg = LinearRegression()
    linreg.fit(X_train, y_train)
    results.append(evaluate(linreg, X_test, y_test, "LinearRegression"))

    rf = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    results.append(evaluate(rf, X_test, y_test, "RandomForest"))

    xgb = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    results.append(evaluate(xgb, X_test, y_test, "XGBoost"))

    models = {"LinearRegression": linreg, "RandomForest": rf, "XGBoost": xgb}
    best = min(results, key=lambda r: r["rmse"])
    logger.info("Best model: %s (RMSE=%.4f)", best["model"], best["rmse"])
    return results, models[best["model"]], best["model"]


def feature_importance_report(model, feature_cols: list[str], top_n: int = 15) -> list[tuple[str, float]]:
    if not hasattr(model, "feature_importances_"):
        return []
    importances = model.feature_importances_
    ranked = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)[:top_n]
    logger.info("Top %d features:", top_n)
    for name, imp in ranked:
        logger.info("  %-30s %.4f", name, imp)
    return ranked


def run(input_path: str | Path, output_dir: str | Path, test_size: float = 0.2):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_processed_data(input_path)
    feature_cols = get_feature_columns(df)
    X, y = prepare_xy(df, feature_cols)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    logger.info("Train: %d rows, Test: %d rows", len(X_train), len(X_test))

    results, best_model, best_name = train_and_compare(X_train, X_test, y_train, y_test)
    importance = feature_importance_report(best_model, feature_cols)

    # Save model + metadata needed by the API to reconstruct the feature vector
    # compress=3 shrinks the RandomForest artifact from ~52MB to ~14MB with no accuracy
    # loss - keeps it small enough to commit to git normally (no Git LFS needed) for deployment
    model_path = output_dir / "rating_model.joblib"
    joblib.dump(best_model, model_path, compress=3)
    logger.info("Saved best model (%s) to %s", best_name, model_path)

    metadata = {
        "model_name": best_name,
        "feature_columns": feature_cols,
        "metrics": results,
        "top_features": [{"feature": f, "importance": float(i)} for f, i in importance],
    }
    metadata_path = output_dir / "model_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved metadata to %s", metadata_path)

    return results, best_model


def main():
    parser = argparse.ArgumentParser(description="Train the Zomato rating prediction model")
    parser.add_argument("--input", default="data/processed/zomato_processed.csv")
    parser.add_argument("--output", default="src/models/")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()
    run(args.input, args.output, args.test_size)


if __name__ == "__main__":
    main()
