"""
Sentiment analysis on individual Zomato reviews.

The `reviews_list` column in the raw CSV is a stringified list of (rating_label, text)
tuples per restaurant - e.g. one restaurant might have 20 individual customer reviews,
each with its own star rating and text. This module:

1. Extracts every individual review into a long-format table (one row per review)
2. Derives a sentiment label (negative / neutral / positive) from each review's star rating
3. Trains a TF-IDF + Logistic Regression classifier to predict sentiment from text ALONE
   (no star rating) - this is what lets the model score sentiment on new text at inference
   time, e.g. through the API, where no star rating is available
4. Provides keyword extraction (which words drive each sentiment class) and per-restaurant
   aggregation utilities

Usage:
    python -m src.sentiment extract --input data/raw/zomato.csv --output data/processed/reviews_long.csv
    python -m src.sentiment train --input data/processed/reviews_long.csv --output src/models/
"""

from __future__ import annotations

import argparse
import ast
import logging
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MAX_TRAIN_SAMPLES = 200_000  # cap for training speed; full extracted set is still saved to disk


def _parse_review_tuples(raw: str) -> list[tuple[float, str]]:
    """Parse one row's reviews_list string into [(rating, text), ...]."""
    if pd.isna(raw) or raw in ("[]", ""):
        return []
    try:
        parsed = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []
    out = []
    for entry in parsed:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        label, text = entry[0], entry[1]
        if not label or not text:
            continue
        try:
            rating = float(str(label).replace("Rated", "").strip())
        except ValueError:
            continue
        out.append((rating, text))
    return out


def extract_reviews(raw_csv_path: str | Path) -> pd.DataFrame:
    """Flatten the raw Zomato CSV into one row per individual review."""
    raw_csv_path = Path(raw_csv_path)
    logger.info("Loading %s for review extraction", raw_csv_path)
    df = pd.read_csv(raw_csv_path, encoding="latin-1", usecols=["name", "reviews_list"])

    rows = []
    for name, raw in zip(df["name"], df["reviews_list"]):
        for rating, text in _parse_review_tuples(raw):
            rows.append((name, rating, text))

    long_df = pd.DataFrame(rows, columns=["restaurant_name", "review_rating", "review_text"])
    logger.info("Extracted %d individual reviews from %d restaurants", len(long_df), df["name"].nunique())
    return long_df


def clean_text(text: str) -> str:
    """Strip the 'RATED\\n' scrape artifact, mangled-encoding byte sequences (repeated
    Ã/Â byte pairs from a latin-1/utf-8 mismatch during the original scrape), and
    collapse whitespace."""
    text = re.sub(r"^RATED\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[ÃÂ]", "", text)  # mangled multi-byte encoding artifacts
    text = re.sub(r"[\x80-\x9f]", "", text)  # stray control-range bytes from the same corruption
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def label_sentiment(rating: float) -> str:
    if rating <= 2.5:
        return "negative"
    if rating <= 3.5:
        return "neutral"
    return "positive"


def prepare_labeled_data(long_df: pd.DataFrame) -> pd.DataFrame:
    df = long_df.copy()
    df["review_text"] = df["review_text"].apply(clean_text)
    df = df[df["review_text"].str.len() > 5]  # drop empty/near-empty reviews
    # An outlet listed several times repeats its reviews; drop identical cleaned texts so the
    # same model input can't land in both the train and test split.
    before = len(df)
    df = df.drop_duplicates(subset="review_text")
    logger.info("Dropped %d duplicate review texts (%d remain)", before - len(df), len(df))
    df["sentiment"] = df["review_rating"].apply(label_sentiment)
    logger.info("Sentiment label distribution:\n%s", df["sentiment"].value_counts())
    return df


def train_classifier(df: pd.DataFrame, max_samples: int = MAX_TRAIN_SAMPLES):
    """Trains TF-IDF + Logistic Regression on a stratified sample (capped at max_samples
    for training speed - the full extracted dataset stays on disk for aggregation use)."""
    if len(df) > max_samples:
        per_class = max_samples // 3
        df = pd.concat(
            [g.sample(min(len(g), per_class), random_state=42) for _, g in df.groupby("sentiment")]
        )
        logger.info("Subsampled to %d reviews for training (stratified by sentiment)", len(df))

    X_train, X_test, y_train, y_test = train_test_split(
        df["review_text"], df["sentiment"], test_size=0.2, random_state=42, stratify=df["sentiment"]
    )

    vectorizer = TfidfVectorizer(max_features=20_000, ngram_range=(1, 2), stop_words="english", min_df=3)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X_train_vec, y_train)

    preds = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    report = classification_report(y_test, preds)
    logger.info("Accuracy=%.4f  Macro-F1=%.4f", acc, f1)
    logger.info("Classification report:\n%s", report)

    metrics = {"accuracy": acc, "macro_f1": f1, "report": report}
    return clf, vectorizer, metrics


def top_keywords_per_class(clf: LogisticRegression, vectorizer: TfidfVectorizer, top_n: int = 15) -> dict:
    """Returns the words with the strongest positive coefficient for each sentiment class -
    i.e. the words most predictive of that class."""
    feature_names = np.array(vectorizer.get_feature_names_out())
    result = {}
    for i, cls in enumerate(clf.classes_):
        coefs = clf.coef_[i] if len(clf.classes_) > 2 else clf.coef_[0] * (1 if cls == clf.classes_[1] else -1)
        top_idx = np.argsort(coefs)[-top_n:][::-1]
        result[cls] = feature_names[top_idx].tolist()
    return result


def run_extract(input_path: str | Path, output_path: str | Path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    long_df = extract_reviews(input_path)
    long_df.to_csv(output_path, index=False)
    logger.info("Saved extracted reviews to %s", output_path)


def run_train(input_path: str | Path, output_dir: str | Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    long_df = pd.read_csv(input_path)
    labeled = prepare_labeled_data(long_df)
    clf, vectorizer, metrics = train_classifier(labeled)
    keywords = top_keywords_per_class(clf, vectorizer)

    logger.info("Top keywords per class:")
    for cls, words in keywords.items():
        logger.info("  %-10s %s", cls, ", ".join(words[:10]))

    joblib.dump(clf, output_dir / "sentiment_model.joblib")
    joblib.dump(vectorizer, output_dir / "sentiment_vectorizer.joblib")
    logger.info("Saved sentiment model + vectorizer to %s", output_dir)

    return clf, vectorizer, metrics, keywords


def predict_sentiment(texts: list[str], clf, vectorizer) -> list[str]:
    """Predict sentiment for new, unseen review text (no rating needed) - this is the
    function the API calls at inference time."""
    cleaned = [clean_text(t) for t in texts]
    vecs = vectorizer.transform(cleaned)
    return clf.predict(vecs).tolist()


def aggregate_restaurant_sentiment(labeled_df: pd.DataFrame) -> pd.DataFrame:
    """Per-restaurant sentiment distribution, useful as an alternative/complement to the
    `avg_review_rating` numeric feature used in src/train.py."""
    return (
        labeled_df.groupby("restaurant_name")["sentiment"]
        .value_counts(normalize=True)
        .unstack(fill_value=0)
        .reset_index()
    )


def main():
    parser = argparse.ArgumentParser(description="Extract reviews and train sentiment classifier")
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser("extract", help="Flatten raw CSV into long-format reviews")
    extract_parser.add_argument("--input", default="data/raw/zomato.csv")
    extract_parser.add_argument("--output", default="data/processed/reviews_long.csv")

    train_parser = subparsers.add_parser("train", help="Train the sentiment classifier")
    train_parser.add_argument("--input", default="data/processed/reviews_long.csv")
    train_parser.add_argument("--output", default="src/models/")

    args = parser.parse_args()
    if args.command == "extract":
        run_extract(args.input, args.output)
    elif args.command == "train":
        run_train(args.input, args.output)


if __name__ == "__main__":
    main()
