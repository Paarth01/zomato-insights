import pandas as pd
import pytest

from src.preprocessing import (
    clean_binary_flags,
    clean_cost,
    clean_rate,
    encode_cuisines,
    encode_location,
    encode_rest_type,
    parse_reviews,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "name": ["A", "B", "C", "D"],
            "rate": ["4.1/5", "NEW", "-", "3.5/5"],
            "approx_cost(for two people)": ["800", "1,200", None, "500"],
            "online_order": ["Yes", "No", "Yes", "Yes"],
            "book_table": ["No", "No", "Yes", "No"],
            "location": ["Indiranagar"] * 4,
            "rest_type": ["Casual Dining", "Cafe", "Casual Dining", "Quick Bites"],
            "cuisines": ["North Indian, Chinese", "Cafe, Continental", "North Indian", None],
            "reviews_list": [
                "[('Rated 4.0', 'RATED\\n  good'), ('Rated 5.0', 'RATED\\n  great')]",
                "[]",
                "[('Rated 3.0', 'RATED\\n  okay')]",
                None,
            ],
        }
    )


def test_clean_rate_parses_valid_and_invalid(sample_df):
    df = clean_rate(sample_df)
    assert df["rate"].iloc[0] == 4.1
    assert pd.isna(df["rate"].iloc[1])  # "NEW"
    assert pd.isna(df["rate"].iloc[2])  # "-"
    assert df["rate"].iloc[3] == 3.5


def test_clean_cost_strips_commas_and_casts_int(sample_df):
    df = clean_cost(sample_df)
    assert df["approx_cost_for_two"].iloc[0] == 800
    assert df["approx_cost_for_two"].iloc[1] == 1200
    assert pd.isna(df["approx_cost_for_two"].iloc[2])


def test_clean_binary_flags_converts_yes_no(sample_df):
    df = clean_binary_flags(sample_df)
    assert df["online_order"].tolist() == [1, 0, 1, 1]
    assert df["book_table"].tolist() == [0, 0, 1, 0]


def test_parse_reviews_extracts_count_and_avg_rating(sample_df):
    df = parse_reviews(sample_df)
    assert df["review_count"].iloc[0] == 2
    assert df["avg_review_rating"].iloc[0] == pytest.approx(4.5)
    assert df["review_count"].iloc[1] == 0
    assert pd.isna(df["avg_review_rating"].iloc[1])
    assert df["review_count"].iloc[3] == 0  # None input handled gracefully


def test_encode_location_buckets_rare_categories(sample_df):
    df = encode_location(sample_df, min_count=10)  # all 4 rows are "Indiranagar" -> rare
    assert (df["location_clean"] == "Other").all()
    assert "location_freq_encoded" in df.columns


def test_encode_rest_type_handles_missing(sample_df):
    df = sample_df.copy()
    df.loc[0, "rest_type"] = None
    result = encode_rest_type(df, min_count=1)
    assert result["rest_type"].iloc[0] == "Unknown"


def test_encode_cuisines_creates_binary_columns(sample_df):
    df = encode_cuisines(sample_df, top_n=5)
    assert "cuisine_north_indian" in df.columns
    assert df["cuisine_north_indian"].iloc[0] == 1
    assert df["cuisine_north_indian"].iloc[1] == 0
    # row with None cuisines should not error, count = 0
    assert df["cuisine_count"].iloc[3] == 0
