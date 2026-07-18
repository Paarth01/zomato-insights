"""
FastAPI service for the Zomato Insights project.

Loads the trained rating regressor and sentiment classifier at startup and exposes:
- POST /predict         - structured restaurant features -> predicted rating
- POST /sentiment        - review text -> sentiment (negative/neutral/positive)
- POST /sentiment/batch  - multiple review texts -> sentiments
- GET  /model-info       - metrics and feature importances for the loaded rating model
- GET  /health           - liveness + model-loaded check

Run locally:
    uvicorn api.main:app --reload
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from api.schemas import (
    HealthResponse,
    ModelInfoResponse,
    RatingPredictionRequest,
    RatingPredictionResponse,
    SentimentBatchRequest,
    SentimentBatchResponse,
    SentimentRequest,
    SentimentResponse,
)
from src.preprocessing import slugify_cuisine
from src.sentiment import predict_sentiment

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "src" / "models"

models: dict = {}


def load_models() -> dict:
    """Loads all model artifacts from src/models/. Raises FileNotFoundError with a clear
    message if a required artifact is missing, e.g. because train.py / sentiment.py
    haven't been run yet."""
    required = [
        "rating_model.joblib",
        "model_metadata.json",
        "encoding_maps.json",
        "sentiment_model.joblib",
        "sentiment_vectorizer.joblib",
    ]
    missing = [f for f in required if not (MODELS_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model artifacts in {MODELS_DIR}: {missing}. "
            "Run `python -m src.train` and `python -m src.sentiment train` first."
        )

    with open(MODELS_DIR / "model_metadata.json") as f:
        metadata = json.load(f)
    with open(MODELS_DIR / "encoding_maps.json") as f:
        encoding_maps = json.load(f)

    return {
        "rating_model": joblib.load(MODELS_DIR / "rating_model.joblib"),
        "metadata": metadata,
        "encoding_maps": encoding_maps,
        "sentiment_model": joblib.load(MODELS_DIR / "sentiment_model.joblib"),
        "sentiment_vectorizer": joblib.load(MODELS_DIR / "sentiment_vectorizer.joblib"),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading models from %s", MODELS_DIR)
    models.update(load_models())
    logger.info("Models loaded: rating_model=%s, sentiment classes=%s", models["metadata"]["model_name"], models["sentiment_model"].classes_.tolist())
    yield
    models.clear()


app = FastAPI(
    title="Zomato Insights API",
    description="Restaurant rating prediction and review sentiment analysis",
    version="0.1.0",
    lifespan=lifespan,
)


def build_feature_vector(request: RatingPredictionRequest) -> tuple[pd.DataFrame, dict]:
    """Encodes a raw API request into the exact feature vector the rating model expects,
    using the same frequency-encoding maps and cuisine slugs produced during training."""
    feature_cols = models["metadata"]["feature_columns"]
    location_map = models["encoding_maps"]["location_freq_map"]
    rest_type_map = models["encoding_maps"]["rest_type_freq_map"]

    known_location = request.location in location_map
    location_freq = location_map.get(request.location, location_map.get("Other", 0.0))

    known_rest_type = request.rest_type in rest_type_map
    rest_type_freq = rest_type_map.get(request.rest_type, rest_type_map.get("Other", 0.0))

    cuisine_slugs = {slugify_cuisine(c) for c in request.cuisines}
    matched_cuisines = [c for c in request.cuisines if slugify_cuisine(c) in feature_cols]

    row = {
        "online_order": int(request.online_order),
        "book_table": int(request.book_table),
        "votes": request.votes,
        "approx_cost_for_two": request.approx_cost_for_two,
        "location_freq_encoded": location_freq,
        "rest_type_freq_encoded": rest_type_freq,
        "cuisine_count": len(request.cuisines),
        "has_dish_liked": int(request.has_dish_liked),
        "review_count": request.review_count,
        # fall back to the middle of the rating scale if unknown - matches the
        # median-imputation strategy used for this column during training
        "avg_review_rating": request.avg_review_rating if request.avg_review_rating is not None else 3.5,
    }
    for col in feature_cols:
        if col.startswith("cuisine_") and col != "cuisine_count":
            row[col] = int(col in cuisine_slugs)

    X = pd.DataFrame([row])[feature_cols]  # enforce exact training column order
    diagnostics = {
        "known_location": known_location,
        "known_rest_type": known_rest_type,
        "matched_cuisines": matched_cuisines,
    }
    return X, diagnostics


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        rating_model_loaded="rating_model" in models,
        sentiment_model_loaded="sentiment_model" in models,
    )


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info():
    if not models:
        raise HTTPException(status_code=503, detail="Models not loaded")
    return ModelInfoResponse(
        rating_model_name=models["metadata"]["model_name"],
        rating_model_metrics=models["metadata"]["metrics"],
        top_rating_features=models["metadata"]["top_features"],
        sentiment_classes=models["sentiment_model"].classes_.tolist(),
    )


@app.post("/predict", response_model=RatingPredictionResponse)
def predict_rating(request: RatingPredictionRequest):
    if "rating_model" not in models:
        raise HTTPException(status_code=503, detail="Rating model not loaded")

    X, diagnostics = build_feature_vector(request)
    prediction = float(models["rating_model"].predict(X)[0])
    prediction = max(0.0, min(5.0, prediction))  # clip to valid rating range

    return RatingPredictionResponse(
        predicted_rating=round(prediction, 2),
        model_name=models["metadata"]["model_name"],
        known_location=diagnostics["known_location"],
        known_rest_type=diagnostics["known_rest_type"],
        matched_cuisines=diagnostics["matched_cuisines"],
    )


@app.post("/sentiment", response_model=SentimentResponse)
def analyze_sentiment(request: SentimentRequest):
    if "sentiment_model" not in models:
        raise HTTPException(status_code=503, detail="Sentiment model not loaded")

    sentiment = predict_sentiment([request.text], models["sentiment_model"], models["sentiment_vectorizer"])[0]
    return SentimentResponse(sentiment=sentiment, text=request.text)


@app.post("/sentiment/batch", response_model=SentimentBatchResponse)
def analyze_sentiment_batch(request: SentimentBatchRequest):
    if "sentiment_model" not in models:
        raise HTTPException(status_code=503, detail="Sentiment model not loaded")

    sentiments = predict_sentiment(request.texts, models["sentiment_model"], models["sentiment_vectorizer"])
    results = [SentimentResponse(sentiment=s, text=t) for s, t in zip(sentiments, request.texts)]
    return SentimentBatchResponse(results=results)
