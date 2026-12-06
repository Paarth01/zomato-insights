# Zomato Restaurant Insights

End-to-end ML project on the Zomato Bangalore Restaurants dataset (~52K restaurant listings):
rating prediction from structured features + sentiment analysis on review text, served
via a FastAPI endpoint.

## Why this project

Most public notebooks on this dataset stop at EDA. This one is built as a full pipeline:
data cleaning → feature engineering on high-cardinality categoricals (93 locations, 93
restaurant types, 2700+ cuisine combinations) → a trained regression model → an NLP
sentiment layer on ~1.3M review texts → a served API.

## Status

- [x] Data cleaning + feature engineering (`src/preprocessing.py`)
- [x] EDA notebook (`notebooks/01_eda.ipynb`)
- [x] Rating prediction model (`src/train.py`)
- [x] Sentiment analysis (`src/sentiment.py`)
- [x] FastAPI service (`api/main.py`)
- [x] Tests + CI
- [x] Deployment config (Dockerfile, Render, Railway — see Deployment section)

## Project structure

```
zomato-insights/
├── data/
│   ├── raw/               # original zomato.csv (not committed - see below)
│   └── processed/         # cleaned + feature-engineered output
├── notebooks/              # exploration only, not the production pipeline
├── src/
│   ├── preprocessing.py    # cleaning, encoding, feature engineering
│   ├── train.py            # model training + evaluation
│   ├── sentiment.py        # NLP on reviews_list
│   └── models/              # saved model artifacts
├── api/
│   ├── main.py              # FastAPI app
│   └── schemas.py           # pydantic request/response models
├── tests/
└── requirements.txt
```

## Setup

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Data

Source: [Zomato Bangalore Restaurants dataset](https://www.kaggle.com/datasets/absin7/zomato-bangalore-restaurants)
(Kaggle). Download `zomato.csv` and place it in `data/raw/`. The raw file is ~575MB
and is git-ignored — not committed to the repo.

## Usage

Run the preprocessing pipeline:

```bash
python -m src.preprocessing --input data/raw/zomato.csv --output data/processed/
```

This produces `data/processed/zomato_processed.csv` with:
- Cleaned `rate` (float) and `approx_cost_for_two` (int) columns
- Binary `online_order` / `book_table` flags
- Review-derived features: `review_count`, `avg_review_rating`
- Frequency-encoded `location` and `rest_type`
- Multi-hot encoded top-30 `cuisine_*` columns
- `has_dish_liked` presence flag

Train the rating prediction model:

```bash
python -m src.train --input data/processed/zomato_processed.csv --output src/models/
```

Compares Linear Regression, Random Forest, and XGBoost on an 80/20 split, saves the
best-performing model (by RMSE) to `src/models/rating_model.joblib`, and writes
`src/models/model_metadata.json` (feature list, metrics for all 3 models, top feature
importances) — the API loads both at startup.

Extract individual reviews and train the sentiment classifier:

```bash
python -m src.sentiment extract --input data/raw/zomato.csv --output data/processed/reviews_long.csv
python -m src.sentiment train --input data/processed/reviews_long.csv --output src/models/
```

`extract` flattens the raw `reviews_list` column (one listing row → many reviews) into
`reviews_long.csv`, one row per individual review with its own star rating and text —
1,317,699 review texts across all listing rows (the raw CSV has 8,792 unique restaurant
names). The count is per listing row, not deduplicated: an outlet that appears in several
listings contributes its reviews once per listing, and those repeats are included.
`train` derives a
3-class sentiment label from each review's star rating (≤2.5 negative, 3–3.5 neutral,
>3.5 positive), then fits TF-IDF + Logistic Regression to predict sentiment from **text
alone** — the model never sees the star rating at inference time, which is what makes it
usable on new review text through the API later.

Saves `src/models/sentiment_model.joblib` and `src/models/sentiment_vectorizer.joblib`.

## EDA notebook

`notebooks/01_eda.ipynb` (pre-executed, with rendered charts) covers:

1. Rating distribution - ratings cluster tightly in ~3.4-4.3, explaining why the
   model's RMSE of 0.16 should be read against a narrow band, not the full 0-5 scale
2. Cost vs rating - only a weak-to-moderate relationship (correlation 0.387, r² ≈ 0.15)
3. Top cuisines by count vs by average rating
4. Restaurant density by locality - a long-tail distribution that justifies the
   frequency-encoding choice over one-hot encoding
5. Online order / table booking vs rating (boxplots)
6. Votes vs rating - explains why `votes` is the model's dominant feature: low-vote
   restaurants show much higher rating variance, high-vote ones cluster tightly
7. Correlation heatmap across all key numeric features

Each finding is cross-referenced against the trained model's feature importances, so
the notebook and `src/train.py` tell a consistent story rather than being disconnected
artifacts.

## Running the API

```bash
uvicorn api.main:app --reload
```

Interactive docs at `http://127.0.0.1:8000/docs`. Endpoints:

- `POST /predict` - restaurant features → predicted rating
- `POST /sentiment` - review text → sentiment (negative/neutral/positive)
- `POST /sentiment/batch` - multiple review texts → sentiments
- `GET /model-info` - rating model metrics + feature importances
- `GET /health` - liveness check

Example:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "online_order": true, "book_table": false, "votes": 500,
    "approx_cost_for_two": 800, "location": "Indiranagar",
    "rest_type": "Casual Dining", "cuisines": ["North Indian", "Chinese"],
    "has_dish_liked": true, "review_count": 40, "avg_review_rating": 4.1
  }'
# {"predicted_rating": 4.17, "model_name": "RandomForest", "known_location": true, ...}
```

The API encodes a raw `location`/`rest_type`/`cuisines` request using the exact same
frequency-encoding maps and cuisine slugs produced during training (persisted to
`src/models/encoding_maps.json` by `src/preprocessing.py`), so predictions stay
consistent with the trained model. Unseen locations/types fall back to the "Other"
bucket's frequency rather than erroring.

## Deployment

The API is containerized and ready to deploy. A few things worth knowing first:

- **Model artifacts are committed to git** (`src/models/*.joblib`, `*.json`) — the
  RandomForest model is saved with `compress=3`, shrinking it from ~52MB to ~13MB,
  small enough for a normal `git push` without Git LFS.
- **`requirements-api.txt`** is a slim runtime-only dependency list (no jupyter/
  matplotlib/pytest) — keeps the deployed image small. `scikit-learn` is pinned to
  `1.8.0` to exactly match the version the models were trained with, avoiding
  `InconsistentVersionWarning` risk in production.
- **`Dockerfile`** builds a container running `uvicorn api.main:app` on port 8000.

### Deploy to Render (free tier, recommended)

1. Push this repo to GitHub (model files included — see above).
2. On [render.com](https://render.com), click **New → Blueprint**, connect your repo.
   Render will detect `render.yaml` and configure everything automatically.
3. Alternatively, without the blueprint: **New → Web Service** → connect repo → set
   **Environment: Docker** → deploy. Render will use the `Dockerfile` directly.
4. First deploy takes a few minutes. Once live, test with:
   ```bash
   curl https://<your-app>.onrender.com/health
   ```

Free tier note: Render's free web services spin down after 15 minutes of inactivity
and take ~30-60s to wake on the next request — expected, not a bug, worth mentioning
if you link this in an interview.

### Deploy to Railway (Docker-free alternative)

1. Push to GitHub.
2. On [railway.app](https://railway.app), **New Project → Deploy from GitHub repo**.
3. Railway auto-detects the `Procfile` and Python environment — no Dockerfile needed.
4. Set the start command if it isn't picked up automatically:
   `uvicorn api.main:app --host 0.0.0.0 --port $PORT`

### Local Docker test

```bash
docker build -t zomato-api .
docker run -p 8000:8000 zomato-api
curl http://localhost:8000/health
```

## Key engineering decisions

- **Cuisines** are a comma-separated multi-label field with 2723 unique *combinations*.
  Rather than one-hot encoding combinations, we split into individual cuisines and
  multi-hot encode the top 30 by frequency (covers the large majority of restaurants).
- **Location / rest_type** (93 unique values each) are frequency-encoded rather than
  one-hot encoded, with rare categories (<50 occurrences) bucketed as "Other" to avoid
  the model overfitting on locations with a handful of restaurants.
- **`dish_liked`** is missing for ~54% of rows. Rather than drop the column or impute a
  fake value, it's converted to a `has_dish_liked` presence flag.
- **`reviews_list`** is a stringified Python list of `(rating_label, review_text)` tuples
  scraped from Zomato. Parsed via `ast.literal_eval`; used for a `review_count` /
  `avg_review_rating` feature here, and for the standalone sentiment model in
  `src/sentiment.py`.

## Model results

Trained on 41,622 listings with a valid rating (80/20 train/test split), predicting
`rate` (observed range 1.8–4.9):

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 0.286 | 0.213 | 0.572 |
| **Random Forest** (best) | **0.163** | **0.109** | **0.861** |
| XGBoost | 0.179 | 0.125 | 0.832 |

Top features by importance: `votes` (0.46), `avg_review_rating` (0.29), `review_count`
(0.08), `approx_cost_for_two` (0.03), `location_freq_encoded` (0.03). Vote count and
review-derived signals dominate — cuisine and location matter, but much less than how
much engagement a restaurant already has.

Random Forest outperforming XGBoost here is itself worth noting in a writeup — on this
feature set the relationships are apparently non-linear but not gradient-boosting-friendly
(likely because a few features like `votes` dominate and RF's bagging handles that
robustly without needing the sequential correction XGBoost relies on).

### Sentiment classifier

TF-IDF (top 20k terms, 1-2 grams) + Logistic Regression, trained on a 200k-review
stratified sample (of 1.3M extracted reviews), predicting 3-class sentiment from text
alone:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| negative | 0.89 | 0.91 | 0.90 |
| neutral | 0.81 | 0.82 | 0.82 |
| positive | 0.88 | 0.86 | 0.87 |

**Accuracy: 86.2%, Macro-F1: 86.2%**. Neutral is the hardest class to separate (expected —
it's the fuzziest sentiment boundary), negative is the easiest (strong, distinctive
vocabulary like "pathetic", "stale", "worst"). Top predictive words per class are clean
and intuitive on inspection, which is a good sanity check that the model learned real
signal rather than noise.

> **Note:** these figures, and the committed `sentiment_model.joblib` /
> `sentiment_vectorizer.joblib`, were produced before `train` dropped exact-duplicate
> review texts. `extract` keeps every review from every listing row with no
> deduplication, so identical texts could land in both the train and test split; the
> 86.2% figures may therefore be optimistic. To refresh them, re-run
> `python -m src.sentiment train --input data/processed/reviews_long.csv --output <dir>`
> and read the logged accuracy, macro-F1 and classification report (`--output` defaults
> to `src/models/`, which overwrites the artifacts the API serves).

## License

Dataset is publicly available on Kaggle for research/educational use.
