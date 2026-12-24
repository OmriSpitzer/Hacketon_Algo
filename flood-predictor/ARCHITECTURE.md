# Flood Predictor Architecture

## Overview

The flood predictor is an async FastAPI microservice that scores weekly flood risk from geolocation and weather history using scikit-learn, SciPy, and NumPy. On startup it calls an upstream data API, writes the returned geolocation catalog and weather history into MongoDB, then serves the main route, health, training, and prediction. Training reads weekly features from MongoDB, fits a versioned sklearn pipeline, and stores model metadata plus artifacts so inference stays request-scoped and reproducible.

## Folder architecture

```
flood-predictor/
├── ARCHITECTURE.md
├── README.md
├── pyproject.toml
├── uv.lock
├── Dockerfile
├── compose.yaml                      # app + MongoDB
├── .env.example
├── __init__.py
├── main.py                           # app factory + lifespan
├── api/
│   ├── deps.py
│   └── routes.py                     # GET /, GET /health, POST /train, POST /predict
├── core/
│   ├── config.py                     # pydantic-settings, Mongo URI, data API URL
│   ├── logging.py
│   └── lifespan.py                   # Mongo connect + startup API ingest
├── clients/
│   └── data_api.py                   # upstream geolocation + weather client
├── db/
│   ├── mongo.py                      # Motor client, indexes, health ping
│   └── repositories/
│       ├── locations.py
│       ├── weather.py
│       ├── features.py
│       ├── labels.py
│       └── models.py
├── domain/
│   ├── features.py
│   └── risk.py
├── data/
│   ├── ingest.py                     # API payload -> MongoDB documents
│   ├── weekly.py                     # ISO-week aggregation
│   ├── schemas.py
│   └── artifacts/
│       └── models/
│           └── <version>/
│               └── pipeline.joblib
├── ml/
│   ├── pipeline.py
│   ├── trainer.py
│   ├── predictor.py
│   └── registry.py
├── schemas/
│   ├── train.py
│   ├── predict.py
│   └── health.py
├── services/
│   ├── startup.py
│   ├── training.py
│   └── inference.py
└── tests/
    ├── conftest.py
    ├── test_health.py
    ├── test_train.py
    └── test_predict.py
```

| Path | Role |
| --- | --- |
| `core/lifespan.py` | Opens MongoDB, pulls startup data from the upstream API, and hydrates collections |
| `clients/data_api.py` | HTTP client for geolocation and weather history |
| `db/` | Motor connection, indexes, and collection repositories |
| `data/` | Validates API payloads and materializes weekly feature documents |
| `ml/` | Feature pipeline, training, inference, and model registry |
| `api/routes.py` | HTTP surface for `/`, `/health`, `/train`, and `/predict` |

Runtime stack: Python 3.12, FastAPI, Uvicorn, Pydantic v2, scikit-learn, SciPy, NumPy, MongoDB, Motor, HTTPX, and `uv` for dependency locking.

### NoSQL connection

MongoDB is the system of record. The service connects with Motor using `MONGO_URI` and `MONGO_DB` from settings. Lifespan creates indexes, then `/health` pings the database.

| Collection | Document key | Contents |
| --- | --- | --- |
| `locations` | `location_id` | Geolocation catalog from the startup API |
| `weather_observations` | `location_id` + `observed_at` | Raw weather history from the startup API |
| `weekly_features` | `location_id` + `iso_week` | Engineered weekly training and inference rows |
| `flood_labels` | `location_id` + `iso_week` | Supervised targets used by `/train` |
| `model_registry` | `model_version` | Metrics, feature schema hash, artifact path, `trained_at` |
| `ingest_runs` | `run_id` | Startup sync status, source API, record counts |

Indexes: unique `location_id` on `locations`; compound `{location_id: 1, observed_at: 1}` on `weather_observations`; compound `{location_id: 1, iso_week: 1}` on `weekly_features` and `flood_labels`.

## Datasets used

- **Geolocation catalog** — fetched from the upstream data API at startup and stored in `locations`. Fields: `location_id`, latitude, longitude, elevation, basin id, distance to water, land-use class, soil type, drainage index.
- **Weather history** — fetched from the same startup API and stored in `weather_observations`. Fields: `location_id`, timestamp, precipitation, temperature, humidity, wind speed, pressure, soil moisture.
- **Weekly flood labels** — stored in `flood_labels` as `location_id`, `iso_week`, and flood outcome. Used by `/train` as the supervised target.
- **Weekly feature documents** — stored in `weekly_features`, one document per location-week: rainfall sum/max, 2–4 week rolling precipitation, temperature and humidity summaries, antecedent wetness, and geolocation attributes.
- **Model registry records** — stored in `model_registry` with feature schema hash, training window, metrics, and the path to `pipeline.joblib`.

## ML pipeline

Startup pulls source data over HTTP, persists it in MongoDB, and builds weekly features. `/train` reads those collections, fits a calibrated gradient-boosted classifier, and registers the artifact. `/predict` loads the latest model and scores a location-week from MongoDB.

```mermaid
flowchart LR
    subgraph startup [Lifespan startup]
        A[Connect Motor to MongoDB] --> B[Call upstream data API]
        B --> C[Upsert locations]
        B --> D[Upsert weather observations]
        C --> E[Validate documents]
        D --> E
        E --> F[Join geo attributes]
        F --> G[Clean, impute, clip outliers]
        G --> H[Aggregate to ISO week]
        H --> I[Build lags, rolling rain, wetness]
        I --> J[Write weekly_features]
    end

    subgraph train [POST /train]
        J --> K[Read features and labels from MongoDB]
        K --> L[Time-aware split]
        L --> M[ColumnTransformer]
        M --> N[HistGradientBoostingClassifier]
        N --> O[Probability calibration]
        O --> P[Write pipeline.joblib]
        O --> Q[Insert model_registry document]
    end

    subgraph infer [POST /predict]
        J --> R[Load location-week features]
        Q --> S[Load latest registered model]
        R --> T[Score flood probability]
        S --> T
        T --> U[Map to weekly risk band]
    end
```

Pipeline stages:

1. **Connect** — lifespan opens the MongoDB client and verifies the ping.
2. **Fetch** — the service calls the upstream data API for geolocation and weather history.
3. **Persist** — payloads are validated and upserted into `locations` and `weather_observations`.
4. **Join** — static site attributes are attached to each weather observation.
5. **Clean** — gaps are imputed and extremes clipped with NumPy and SciPy.
6. **Aggregate** — observations are reduced to ISO-week totals, maxima, and means.
7. **Feature engineering** — lagged rainfall, rolling windows, antecedent precipitation, and geolocation features are written to `weekly_features`.
8. **Train** — `/train` reads MongoDB, fits `ColumnTransformer` plus `HistGradientBoostingClassifier`, and calibrates probabilities.
9. **Register** — the fitted pipeline is saved and a `model_registry` document is inserted.
10. **Predict** — `/predict` loads the location-week vector from MongoDB and returns probability plus risk band.

## API endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Main route. Service identity, version, OpenAPI link, and live endpoint list. |
| `GET` | `/health` | Liveness and readiness: process up, MongoDB reachable, startup ingest complete, model registered. |
| `POST` | `/train` | Retrains the weekly model from MongoDB features and labels, then registers a new artifact version. |
| `POST` | `/predict` | Scores weekly flood risk for a location and target week from MongoDB features and the latest artifact. |

Startup data is pulled by the service from the upstream data API. The four routes above are the public HTTP surface of this microservice.

### `GET /`

```json
{
  "service": "flood-predictor",
  "version": "1.0.0",
  "docs": "/docs",
  "endpoints": ["/", "/health", "/train", "/predict"]
}
```

### `GET /health`

```json
{
  "status": "ok",
  "mongo_connected": true,
  "datasets_loaded": true,
  "ingest_run_id": "startup-2026-12-24T09:00:00Z",
  "model_loaded": true,
  "model_version": "2026w52",
  "last_trained_at": "2026-12-24T09:05:00Z"
}
```

### `POST /train`

Request:

```json
{
  "start_week": "2024-W01",
  "end_week": "2026-W51",
  "hyperparameters": {
    "max_depth": 6,
    "learning_rate": 0.08
  }
}
```

Response:

```json
{
  "status": "trained",
  "model_version": "2026w52",
  "samples": 18420,
  "metrics": {
    "roc_auc": 0.91,
    "precision": 0.84,
    "recall": 0.79
  },
  "artifact_path": "data/artifacts/models/2026w52"
}
```

### `POST /predict`

Request:

```json
{
  "location_id": "basin-17",
  "target_week": "2026-W52"
}
```

Response:

```json
{
  "location_id": "basin-17",
  "target_week": "2026-W52",
  "flood_probability": 0.73,
  "risk_label": "high",
  "model_version": "2026w52"
}
```

`risk_label` bands: `low` (`< 0.33`), `medium` (`0.33–0.66`), `high` (`> 0.66`).
