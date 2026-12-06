"""
Preprocessing pipeline for the Zomato Bangalore Restaurants dataset.

Handles:
- Parsing/cleaning the `rate` and `approx_cost(for two people)` columns
- Missing value handling
- Feature engineering for high-cardinality categoricals (location, rest_type, cuisines)
- Parsing the `reviews_list` column into a usable (rating, review_text) structure

Usage:
    python -m src.preprocessing --input data/raw/zomato.csv --output data/processed/
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Columns we don't need for modeling (kept in raw data, dropped before training)
DROP_COLUMNS = ["url", "address", "phone", "menu_item"]

TOP_N_CUISINES = 30  # multi-hot encode only the most common cuisines; rest bucketed as "other"


def load_data(path: str | Path) -> pd.DataFrame:
    """Load the raw Zomato CSV. Uses latin-1 encoding — the file has non-UTF8 bytes
    in review text (mangled emoji/quote characters from the original scrape)."""
    path = Path(path)
    logger.info("Loading data from %s", path)
    df = pd.read_csv(path, encoding="latin-1")
    logger.info("Loaded %d rows, %d columns", *df.shape)
    return df


def clean_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Convert 'rate' from strings like '4.1/5', 'NEW', '-' to a float column.
    Rows with no valid rating (NEW / '-' / NaN) are kept but rate becomes NaN;
    caller decides whether to drop them (dropped for the supervised model, kept for EDA)."""
    df = df.copy()

    def _parse(val):
        if pd.isna(val):
            return np.nan
        val = str(val).strip()
        if val in ("NEW", "-"):
            return np.nan
        try:
            return float(val.split("/")[0])
        except (ValueError, IndexError):
            return np.nan

    df["rate"] = df["rate"].apply(_parse)
    logger.info("Parsed 'rate': %d valid, %d missing", df["rate"].notna().sum(), df["rate"].isna().sum())
    return df


def clean_cost(df: pd.DataFrame) -> pd.DataFrame:
    """Convert 'approx_cost(for two people)' from strings like '1,200' to int."""
    df = df.copy()
    col = "approx_cost(for two people)"

    def _parse(val):
        if pd.isna(val):
            return np.nan
        try:
            return int(str(val).replace(",", "").strip())
        except ValueError:
            return np.nan

    df[col] = df[col].apply(_parse)
    df = df.rename(columns={col: "approx_cost_for_two"})
    logger.info(
        "Parsed cost: %d valid, %d missing",
        df["approx_cost_for_two"].notna().sum(),
        df["approx_cost_for_two"].isna().sum(),
    )
    return df


def clean_binary_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Convert online_order / book_table Yes/No columns to 0/1 ints."""
    df = df.copy()
    for col in ["online_order", "book_table"]:
        df[col] = (df[col].str.strip().str.lower() == "yes").astype(int)
    return df


def parse_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Parse the stringified list of (rating_label, review_text) tuples in reviews_list
    into structured columns: review_count, avg_review_rating.
    The raw text itself is intentionally NOT kept in the processed dataframe here —
    that lives in src/sentiment.py, which reads reviews_list from the raw file directly.
    """
    df = df.copy()

    def _extract_ratings(raw):
        if pd.isna(raw) or raw in ("[]", ""):
            return []
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return []
        ratings = []
        for entry in parsed:
            if not isinstance(entry, (list, tuple)) or len(entry) < 1:
                continue
            label = entry[0]
            if not label:
                continue
            try:
                ratings.append(float(str(label).replace("Rated", "").strip()))
            except ValueError:
                continue
        return ratings

    parsed_ratings = df["reviews_list"].apply(_extract_ratings)
    df["review_count"] = parsed_ratings.apply(len)
    df["avg_review_rating"] = parsed_ratings.apply(lambda r: np.mean(r) if r else np.nan)
    logger.info("Parsed reviews_list: avg review_count=%.1f", df["review_count"].mean())
    return df


def encode_location(df: pd.DataFrame, min_count: int = 50) -> pd.DataFrame:
    """Frequency-encode `location` (93 unique values). Rare locations (< min_count
    occurrences) are bucketed as 'Other' before encoding to avoid overfitting on
    locations with only a handful of restaurants."""
    df = df.copy()
    counts = df["location"].value_counts()
    rare = counts[counts < min_count].index
    df["location_clean"] = df["location"].where(~df["location"].isin(rare), "Other")
    freq = df["location_clean"].value_counts(normalize=True)
    df["location_freq_encoded"] = df["location_clean"].map(freq)
    return df


def encode_rest_type(df: pd.DataFrame, min_count: int = 50) -> pd.DataFrame:
    """Same frequency-encoding treatment for rest_type (93 unique values, e.g.
    'Casual Dining', 'Quick Bites', 'Cafe, Casual Dining' combos)."""
    df = df.copy()
    df["rest_type"] = df["rest_type"].fillna("Unknown")
    counts = df["rest_type"].value_counts()
    rare = counts[counts < min_count].index
    df["rest_type_clean"] = df["rest_type"].where(~df["rest_type"].isin(rare), "Other")
    freq = df["rest_type_clean"].value_counts(normalize=True)
    df["rest_type_freq_encoded"] = df["rest_type_clean"].map(freq)
    return df


def slugify_cuisine(cuisine: str) -> str:
    """Converts a raw cuisine name (e.g. 'North Indian') to the column-name slug used
    for the multi-hot cuisine_* features (e.g. 'cuisine_north_indian'). Shared with the
    API so a raw cuisine string from a request is encoded identically to training time."""
    return f"cuisine_{cuisine.strip().lower().replace(' ', '_')}"


def encode_cuisines(df: pd.DataFrame, top_n: int = TOP_N_CUISINES) -> pd.DataFrame:
    """Multi-hot encode cuisines. The raw column has 2723 unique *combinations*
    (e.g. 'North Indian, Mughlai, Chinese'), so we first split into individual
    cuisines, then keep only the top-N most frequent as binary columns."""
    df = df.copy()
    df["cuisines"] = df["cuisines"].fillna("")
    split_cuisines = df["cuisines"].apply(lambda s: [c.strip() for c in s.split(",") if c.strip()])

    all_cuisines = pd.Series([c for row in split_cuisines for c in row])
    top_cuisines = all_cuisines.value_counts().head(top_n).index.tolist()
    logger.info("Top %d cuisines selected out of %d unique individual cuisines", top_n, all_cuisines.nunique())

    for cuisine in top_cuisines:
        col_name = slugify_cuisine(cuisine)
        df[col_name] = split_cuisines.apply(lambda row, c=cuisine: int(c in row))

    df["cuisine_count"] = split_cuisines.apply(len)
    return df


def save_encoding_maps(df: pd.DataFrame, output_dir: str | Path) -> None:
    """Persist the location/rest_type frequency-encoding maps derived during this run.
    The API needs these at inference time to encode a raw location/rest_type string the
    exact same way the training data was encoded (same 'rare category -> Other' bucketing,
    same frequency values)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    location_map = (
        df[["location_clean", "location_freq_encoded"]].drop_duplicates().set_index("location_clean")["location_freq_encoded"].to_dict()
    )
    rest_type_map = (
        df[["rest_type_clean", "rest_type_freq_encoded"]]
        .drop_duplicates()
        .set_index("rest_type_clean")["rest_type_freq_encoded"]
        .to_dict()
    )

    maps = {
        "location_freq_map": location_map,
        "rest_type_freq_map": rest_type_map,
    }
    out_path = output_dir / "encoding_maps.json"
    with open(out_path, "w") as f:
        json.dump(maps, f, indent=2)
    logger.info("Saved encoding maps to %s", out_path)


def run_pipeline(input_path: str | Path, output_dir: str | Path, encoding_maps_dir: str | Path = "src/models/") -> pd.DataFrame:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(input_path)
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    df = clean_rate(df)
    df = clean_cost(df)
    df = clean_binary_flags(df)
    df = parse_reviews(df)
    df = encode_location(df)
    df = encode_rest_type(df)
    df = encode_cuisines(df)

    # dish_liked is missing for ~54% of rows — too sparse to impute meaningfully,
    # so we turn it into a presence flag instead of dropping the column outright
    df["has_dish_liked"] = df["dish_liked"].notna().astype(int)

    before = len(df)
    df = df.drop_duplicates()
    logger.info("Dropped %d exact duplicate rows", before - len(df))

    out_path = output_dir / "zomato_processed.csv"
    df.to_csv(out_path, index=False)
    logger.info("Saved processed data to %s (%d rows, %d columns)", out_path, *df.shape)

    save_encoding_maps(df, encoding_maps_dir)
    return df


def main():
    parser = argparse.ArgumentParser(description="Preprocess the Zomato Bangalore dataset")
    parser.add_argument("--input", default="data/raw/zomato.csv", help="Path to raw zomato.csv")
    parser.add_argument("--output", default="data/processed/", help="Output directory for processed data")
    args = parser.parse_args()
    run_pipeline(args.input, args.output)


if __name__ == "__main__":
    main()
