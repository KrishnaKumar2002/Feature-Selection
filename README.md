# Feature Selection Service

Industrial feature selection for realtime and batch data.

This repository gives you a production-shaped service for ranking features on messy tabular data, with a Kaggle-backed dataset workflow, a REST API, a CLI, Docker, Compose, Kubernetes manifests, and tests.

## Start Here

Pick one:

1. [`Quickstart`](#quickstart)
2. [`Dataset`](#dataset)
3. [`API`](#api)
4. [`CLI`](#cli)
5. [`Deploy`](#deploy)
6. [`Tests`](#tests)

## What it does

Given a dataset and a target column, the service ranks features using established selection strategies:

- `ensemble`
- `mrmr`
- `lasso`
- `tree`
- `variance`
- `mutual_info`

The `ensemble` strategy combines normalized scores from the other methods so ranking is less brittle than any single selector.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
uvicorn feature_selection_service.api.app:app --reload
```

Open these URLs:

- `http://127.0.0.1:8000/healthz`
- `http://127.0.0.1:8000/readyz`
- `http://127.0.0.1:8000/docs`

## Dataset

The main reference dataset is the Kaggle-hosted APS failure dataset:

- Kaggle slug: `uciml/aps-failure-at-scania-trucks-data-set`
- Kaggle page: https://www.kaggle.com/datasets/uciml/aps-failure-at-scania-trucks-data-set

Why this dataset fits feature selection work:

- It is a real industrial tabular dataset, not a toy benchmark.
- The positive class is rare, so feature ranking matters.
- The attributes are anonymized, which mirrors production constraints.
- Missing values exist and are encoded as `na`.
- The feature types include numeric counters and histogram-like variables.

Key characteristics:

- Training set: 60,000 examples
- Test set: 16,000 examples
- Features: 171
- Positive examples: 1,000
- Negative examples: 59,000

What that means in practice:

- Missing values must be handled explicitly.
- Class imbalance makes single-method ranking unstable.
- Ensemble selection is usually a better default than one heuristic alone.

If you want a time-series benchmark instead, NASA C-MAPSS is also supported as a dataset reference:

- https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/

## Try It

### 1. Download the Kaggle dataset

```bash
feature-selection-service download --dataset uciml/aps-failure-at-scania-trucks-data-set --output-dir data
```

### 2. Run feature selection on a local file

```bash
feature-selection-service run --input data/aps.csv --target failure --strategy ensemble --top-k 20
```

### 3. Send data to the API

```bash
curl -X POST http://127.0.0.1:8000/v1/feature-selection \
  -H 'Content-Type: application/json' \
  -d '{
    "target": "failure",
    "strategy": "ensemble",
    "top_k": 5,
    "data": [
      {"pressure": 1.0, "temperature": 10, "vibration": 0.1, "failure": 0},
      {"pressure": 2.0, "temperature": 12, "vibration": 0.2, "failure": 0},
      {"pressure": 3.0, "temperature": 14, "vibration": 0.3, "failure": 1}
    ]
  }'
```

## API

### Health

```bash
curl http://127.0.0.1:8000/healthz
```

Expected response:

```json
{"status":"ok","service":"Feature Selection Service","version":"0.1.0"}
```

### Feature selection

`POST /v1/feature-selection`

Request shape:

```json
{
  "target": "failure",
  "strategy": "ensemble",
  "top_k": 20,
  "data": [
    {"pressure": 1.0, "temperature": 10, "vibration": 0.1, "failure": 0}
  ]
}
```

Response shape:

```json
{
  "selected_features": ["pressure", "temperature"],
  "ranked_features": [
    {"feature": "pressure", "score": 0.91},
    {"feature": "temperature", "score": 0.84}
  ],
  "strategy": "ensemble",
  "target": "failure",
  "diagnostics": {
    "feature_count": 3,
    "selected_count": 2
  }
}
```

## CLI

The project ships a command-line tool:

```bash
feature-selection-service --help
```

Available commands:

```bash
feature-selection-service download --dataset uciml/aps-failure-at-scania-trucks-data-set --output-dir data
feature-selection-service run --input data/aps.csv --target failure --strategy ensemble --top-k 20
```

## Deploy

### Docker

```bash
docker build -t feature-selection-service .
docker run -p 8000:8000 feature-selection-service
```

### Docker Compose

```bash
docker compose up --build
```

### Kubernetes

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

## Project Layout

- [`src/feature_selection_service/api/app.py`](src/feature_selection_service/api/app.py) - FastAPI routes
- [`src/feature_selection_service/cli.py`](src/feature_selection_service/cli.py) - CLI entry point
- [`src/feature_selection_service/services/selection.py`](src/feature_selection_service/services/selection.py) - feature ranking logic
- [`src/feature_selection_service/services/kaggle_data.py`](src/feature_selection_service/services/kaggle_data.py) - Kaggle download and local file loading
- [`tests/`](tests) - API and selection tests
- [`Dockerfile`](Dockerfile) - container build
- [`docker-compose.yml`](docker-compose.yml) - local orchestration
- [`k8s/`](k8s) - Kubernetes manifests
- [`openapi.yaml`](openapi.yaml) - API contract

## Tests

```bash
pytest
```

Expected result:

```text
4 passed
```

## Notes on Production Hardening

This baseline is intentionally practical, but a real industrial deployment usually adds:

- source schema validation
- feature store integration
- versioned datasets and feature sets
- drift monitoring
- audit logging
- async batch processing for large tables
- authn/authz at the edge

## Data Workflow

Recommended flow for the APS dataset:

1. Download the dataset from Kaggle.
2. Map the target to a binary failure label.
3. Convert `na` to missing values.
4. Impute or filter missing values.
5. Run several selectors and compare stability across folds.
6. Save the chosen feature list with the dataset version.

## License

Add the license that fits your distribution model before shipping.

