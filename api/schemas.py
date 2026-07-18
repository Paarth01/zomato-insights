"""Pydantic request/response models for the Zomato Insights API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class RatingPredictionRequest(BaseModel):
    online_order: bool = Field(..., description="Whether the restaurant accepts online orders")
    book_table: bool = Field(..., description="Whether the restaurant supports table booking")
    votes: int = Field(..., ge=0, description="Number of Zomato votes/ratings received so far")
    approx_cost_for_two: float = Field(..., gt=0, description="Approximate cost for two people (INR)")
    location: str = Field(..., description="Restaurant locality, e.g. 'Indiranagar'")
    rest_type: str = Field(..., description="Restaurant type, e.g. 'Casual Dining', 'Quick Bites'")
    cuisines: list[str] = Field(..., description="List of cuisines served, e.g. ['North Indian', 'Chinese']")
    has_dish_liked: bool = Field(default=False, description="Whether the restaurant has any standout dishes listed")
    review_count: int = Field(default=0, ge=0, description="Number of reviews received")
    avg_review_rating: float | None = Field(
        default=None, ge=0, le=5, description="Average star rating across reviews, if known"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "online_order": True,
                "book_table": False,
                "votes": 500,
                "approx_cost_for_two": 800,
                "location": "Indiranagar",
                "rest_type": "Casual Dining",
                "cuisines": ["North Indian", "Chinese"],
                "has_dish_liked": True,
                "review_count": 40,
                "avg_review_rating": 4.1,
            }
        }
    )


class RatingPredictionResponse(BaseModel):
    predicted_rating: float
    model_name: str
    known_location: bool = Field(description="False if the location wasn't seen often enough in training data")
    known_rest_type: bool = Field(description="False if the rest_type wasn't seen often enough in training data")
    matched_cuisines: list[str] = Field(description="Which input cuisines matched a known top-30 cuisine feature")


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Review text to analyze")

    model_config = ConfigDict(
        json_schema_extra={"example": {"text": "The food was amazing and the service was excellent!"}}
    )


class SentimentBatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, description="Multiple review texts to analyze")


class SentimentResponse(BaseModel):
    sentiment: str
    text: str


class SentimentBatchResponse(BaseModel):
    results: list[SentimentResponse]


class ModelInfoResponse(BaseModel):
    rating_model_name: str
    rating_model_metrics: list[dict]
    top_rating_features: list[dict]
    sentiment_classes: list[str]


class HealthResponse(BaseModel):
    status: str
    rating_model_loaded: bool
    sentiment_model_loaded: bool
