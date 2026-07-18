import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # triggers lifespan (model loading)
        yield c


def test_health_reports_models_loaded(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["rating_model_loaded"] is True
    assert body["sentiment_model_loaded"] is True


def test_model_info_returns_metrics(client):
    resp = client.get("/model-info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["rating_model_name"] in {"LinearRegression", "RandomForest", "XGBoost"}
    assert len(body["rating_model_metrics"]) == 3
    assert set(body["sentiment_classes"]) == {"negative", "neutral", "positive"}


def test_predict_known_location_and_cuisine(client):
    payload = {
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
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["predicted_rating"] <= 5.0
    assert body["known_location"] is True
    assert body["known_rest_type"] is True
    assert set(body["matched_cuisines"]) == {"North Indian", "Chinese"}


def test_predict_handles_unknown_location_gracefully(client):
    payload = {
        "online_order": False,
        "book_table": False,
        "votes": 10,
        "approx_cost_for_two": 300,
        "location": "Definitely Not A Real Bangalore Locality",
        "rest_type": "Some Made Up Type",
        "cuisines": ["Klingon Cuisine"],
        "has_dish_liked": False,
        "review_count": 0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["known_location"] is False
    assert body["known_rest_type"] is False
    assert body["matched_cuisines"] == []
    assert 0.0 <= body["predicted_rating"] <= 5.0


def test_predict_rejects_invalid_input(client):
    payload = {
        "online_order": True,
        "book_table": False,
        "votes": -5,  # invalid: must be >= 0
        "approx_cost_for_two": 800,
        "location": "Indiranagar",
        "rest_type": "Casual Dining",
        "cuisines": ["North Indian"],
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_sentiment_positive_text(client):
    resp = client.post("/sentiment", json={"text": "The food was amazing and the service was excellent!"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["sentiment"] == "positive"


def test_sentiment_negative_text(client):
    resp = client.post("/sentiment", json={"text": "Terrible, pathetic service and the food was stale."})
    assert resp.status_code == 200
    assert resp.json()["sentiment"] == "negative"


def test_sentiment_batch(client):
    resp = client.post(
        "/sentiment/batch",
        json={"texts": ["amazing delicious food", "worst experience ever, terrible"]},
    )
    assert resp.status_code == 200
    results = resp.json()["results"]
    assert len(results) == 2
    assert results[0]["sentiment"] == "positive"
    assert results[1]["sentiment"] == "negative"


def test_sentiment_rejects_empty_text(client):
    resp = client.post("/sentiment", json={"text": ""})
    assert resp.status_code == 422
