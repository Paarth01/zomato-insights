import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.sentiment import (
    _parse_review_tuples,
    aggregate_restaurant_sentiment,
    clean_text,
    label_sentiment,
    prepare_labeled_data,
    top_keywords_per_class,
    train_classifier,
)


def test_parse_review_tuples_valid_list():
    raw = "[('Rated 4.0', 'RATED\\n  good food'), ('Rated 2.0', 'RATED\\n  bad service')]"
    result = _parse_review_tuples(raw)
    assert result == [(4.0, "RATED\n  good food"), (2.0, "RATED\n  bad service")]


def test_parse_review_tuples_handles_empty_and_malformed():
    assert _parse_review_tuples("[]") == []
    assert _parse_review_tuples("") == []
    assert _parse_review_tuples(None) == []
    assert _parse_review_tuples("not a list at all {{{") == []


def test_clean_text_strips_rated_prefix_and_encoding_artifacts():
    raw = "RATED\n  This place canÃÂ\x83ÃÂ\x82ÃÂ\x82t be beat"
    cleaned = clean_text(raw)
    assert not cleaned.startswith("RATED")
    assert "Ã" not in cleaned


def test_clean_text_collapses_whitespace():
    assert clean_text("RATED\n  too   many\n\nspaces") == "too many spaces"


@pytest.mark.parametrize(
    "rating,expected",
    [(1.0, "negative"), (2.5, "negative"), (3.0, "neutral"), (3.5, "neutral"), (4.0, "positive"), (5.0, "positive")],
)
def test_label_sentiment_thresholds(rating, expected):
    assert label_sentiment(rating) == expected


def test_prepare_labeled_data_drops_short_reviews_and_labels():
    df = pd.DataFrame(
        {
            "restaurant_name": ["A", "B", "C"],
            "review_rating": [5.0, 1.0, 3.0],
            "review_text": ["RATED\n  amazing food, would return", "RATED\n  ok", "RATED\n  it was fine overall"],
        }
    )
    result = prepare_labeled_data(df)
    # "ok" is too short (<=5 chars after cleaning) and gets dropped
    assert len(result) == 2
    assert set(result["sentiment"]) == {"positive", "neutral"}


def test_duplicate_reviews_cannot_straddle_train_and_test(monkeypatch):
    """The same outlet listed several times repeats its reviews. Each review below appears
    3 times in raw form (differing only in scrape artifacts that clean_text removes); after
    prepare_labeled_data no identical text may end up in both train and test."""
    base = (
        [(5.0, f"loved the food here, visit {i}") for i in range(20)]
        + [(1.0, f"hated the food here, visit {i}") for i in range(20)]
        + [(3.0, f"average food here, visit {i}") for i in range(20)]
    )
    rows = [(rating, raw.format(text)) for rating, text in base for raw in ("RATED\n  {}", "RATED {}", "{}  ")]
    long_df = pd.DataFrame(
        {
            "restaurant_name": ["A"] * len(rows),
            "review_rating": [rating for rating, _ in rows],
            "review_text": [text for _, text in rows],
        }
    )

    labeled = prepare_labeled_data(long_df)
    assert len(labeled) == len(base)

    splits = {}

    def capturing_split(*args, **kwargs):
        out = train_test_split(*args, **kwargs)
        splits["train"], splits["test"] = out[0], out[1]
        return out

    monkeypatch.setattr("src.sentiment.train_test_split", capturing_split)
    train_classifier(labeled, max_samples=1000)
    assert set(splits["train"]).isdisjoint(splits["test"])


def test_aggregate_restaurant_sentiment_produces_distribution():
    df = pd.DataFrame(
        {
            "restaurant_name": ["A", "A", "A", "B"],
            "sentiment": ["positive", "positive", "negative", "neutral"],
        }
    )
    result = aggregate_restaurant_sentiment(df)
    row_a = result[result["restaurant_name"] == "A"].iloc[0]
    assert row_a["positive"] == pytest.approx(2 / 3)
    assert row_a["negative"] == pytest.approx(1 / 3)


def test_train_classifier_and_keywords_end_to_end():
    """Small synthetic end-to-end run to confirm the training path doesn't error and
    produces sane, class-appropriate top keywords."""
    positive_texts = ["amazing delicious food loved it", "excellent service great ambience"] * 40
    negative_texts = ["terrible awful food hated it", "poor rude staff bad experience"] * 40
    neutral_texts = ["average okay food nothing special", "decent place could be better"] * 40

    df = pd.DataFrame(
        {
            "review_text": positive_texts + negative_texts + neutral_texts,
            "sentiment": ["positive"] * 80 + ["negative"] * 80 + ["neutral"] * 80,
        }
    )

    clf, vectorizer, metrics = train_classifier(df, max_samples=1000)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert set(clf.classes_) == {"negative", "neutral", "positive"}

    keywords = top_keywords_per_class(clf, vectorizer, top_n=5)
    assert "amazing" in keywords["positive"] or "delicious" in keywords["positive"]
    assert "terrible" in keywords["negative"] or "awful" in keywords["negative"]
