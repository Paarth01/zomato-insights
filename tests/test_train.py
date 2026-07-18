import numpy as np
import pandas as pd
import pytest

from src.train import evaluate, get_feature_columns, prepare_xy


@pytest.fixture
def sample_processed_df():
    n = 50
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "rate": rng.uniform(2.5, 4.8, n),
            "online_order": rng.integers(0, 2, n),
            "book_table": rng.integers(0, 2, n),
            "votes": rng.integers(0, 2000, n),
            "approx_cost_for_two": rng.choice([300, 500, 800, np.nan], n),
            "location_freq_encoded": rng.uniform(0.01, 0.1, n),
            "rest_type_freq_encoded": rng.uniform(0.01, 0.2, n),
            "cuisine_count": rng.integers(1, 5, n),
            "has_dish_liked": rng.integers(0, 2, n),
            "review_count": rng.integers(0, 100, n),
            "avg_review_rating": rng.choice([3.0, 4.0, 5.0, np.nan], n),
            "cuisine_north_indian": rng.integers(0, 2, n),
            "cuisine_chinese": rng.integers(0, 2, n),
        }
    )
    # a few missing targets, to check they're dropped
    df.loc[0:2, "rate"] = np.nan
    return df


def test_get_feature_columns_excludes_cuisine_count_duplicate(sample_processed_df):
    cols = get_feature_columns(sample_processed_df)
    assert cols.count("cuisine_count") == 1
    assert len(cols) == len(set(cols))  # no duplicates at all
    assert "cuisine_north_indian" in cols
    assert "rate" not in cols  # target must never leak into features


def test_prepare_xy_drops_missing_target_and_imputes_features(sample_processed_df):
    feature_cols = get_feature_columns(sample_processed_df)
    X, y = prepare_xy(sample_processed_df, feature_cols)
    assert len(X) == len(y) == 47  # 50 - 3 dropped for missing rate
    assert X.isna().sum().sum() == 0  # all remaining gaps median-imputed
    assert not y.isna().any()


def test_evaluate_returns_expected_metric_keys(sample_processed_df):
    feature_cols = get_feature_columns(sample_processed_df)
    X, y = prepare_xy(sample_processed_df, feature_cols)

    class DummyModel:
        def predict(self, X):
            return np.full(len(X), y.mean())

    result = evaluate(DummyModel(), X, y, "Dummy")
    assert set(result.keys()) == {"model", "rmse", "mae", "r2"}
    assert result["model"] == "Dummy"
    assert result["rmse"] >= 0
