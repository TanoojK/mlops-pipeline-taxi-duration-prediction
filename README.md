# NYC Taxi Trip Duration Prediction — MLOps Pipeline

An end-to-end machine learning pipeline that predicts NYC green taxi trip duration which also covers experiment tracking, model deployment (real-time and batch), and production monitoring.

This repo covers experiment tracking, deployment, and monitoring. Workflow orchestration is currently implemented as a structured training script rather than a scheduled Prefect flow.

## Problem

Given ride details (pickup/dropoff location, trip distance), predict how long a taxi trip will take. The focus of this repo is less "how good is the model" and more "how would this model be tracked, deployed, and monitored in production."

## Architecture

![Architecture Diagram](images/architecture.png)

The pipeline flows through four sequential stages: **Data Preparation** (NYC taxi parquet data) → **Training & Tracking** (MLflow registry) → **Deployment** (Flask + Docker) → **Monitoring** (Evidently + Grafana).

## Tech Stack

| Component | Tool |
|---|---|
| Experiment tracking & model registry | MLflow (PostgreSQL backend, S3 artifact store) |
| Hyperparameter tuning | Hyperopt |
| Model training | XGBoost, scikit-learn |
| Real-time deployment | Flask, Docker, gunicorn |
| Batch deployment | Standalone scoring script pulling models from the MLflow registry |
| Monitoring | Evidently AI, Grafana, PostgreSQL (via Docker Compose) |
| Language | Python 3.10+ |

## Project Structure

```text
.
├── notebooks/
│   ├── duration-prediction.ipynb / .py   # training pipeline: data prep, hyperopt tuning, MLflow logging
│   └── random-forest.ipynb                # experiment comparison
├── deployment/
│   ├── web-services/                      # Flask service using a locally pickled model
│   │   ├── predict.py
│   │   └── Dockerfile
│   ├── web-service-mlflow/                # Flask service loading the model straight from the MLflow registry (AMAZON S3)
│   │   └── predict.py
│   └── batch/
│       └── score.py                       # batch scoring script, pulls model by run ID from the registry
├── taxi-monitoring/
│   ├── evidently_metrics_calculation.py   # computes drift/quality metrics, writes to Postgres
│   ├── dummy_metrics_calculation.py       # simple baseline metrics job
│   ├── docker-compose.yml                 # Postgres + Adminer + Grafana stack
│   ├── config/                            # Grafana datasource/dashboard provisioning
│   └── dashboards/                        # Grafana dashboard JSON
├── models/                                 # trained model artifacts (gitignored , regenerate via notebooks/)
├── data/                                   # sample NYC taxi parquet files (gitignored , see Data section)
├── requirements.txt
└── README.md
```

## What Each Piece Covers

### 1. Experiment Tracking (MLflow)

`notebooks/duration-prediction.py` reads NYC green taxi trip data, engineers features (`PU_DO` pickup/dropoff pair, trip distance), tunes an XGBoost model with Hyperopt, and logs every run's parameters, metrics, and model artifact to MLflow. The MLflow tracking server uses a SQLite backend locally and an S3 bucket for artifact storage.

![Screenshot](images/mlflow_runs.png)
![Screenshot](images/mlflow_model.png)

### 2. Deployment — three variants

- **`deployment/web-services/`** — This is the simplest version: Just loads a locally pickled `(DictVectorizer, model)` tuple and serves predictions via Flask + Docker.
- **`deployment/web-service-mlflow/`** — production-style version: Loads the model directly from the MLflow Model Registry (S3-backed), returning the model version alongside each prediction.
- **`deployment/batch/`** — scores a batch of rides from a parquet file using a model pulled from the registry by run ID, writing results with a generated `ride_id` for traceability.

Example request (`web-services`):

```bash
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{"PUlocationID": 130, "DOlocationID": 205, "trip_distance": 3.66}'
```

### 3. Monitoring

`taxi-monitoring/` runs Evidently AI to compute data drift and model quality metrics against a reference dataset, writes them to PostgreSQL and visualizes them on a Grafana dashboard (`dashboards/data_drift.json`). The stack (Postgres, Adminer, Grafana) is defined in `docker-compose.yml`.

![Screenshot](images/grafana.png)

## Running Locally

### 1. Set up the environment

```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train a model and track it with MLflow

```bash
mlflow server --backend-store-uri sqlite:///mlflow_data/mlflow.db --default-artifact-root ./mlflow_data/mlartifacts
python notebooks/duration-prediction.py
```

> The registry-based scripts (`web-service-mlflow/predict.py`, `batch/score.py`) expect models in an S3-backed artifact store. Set your own bucket via:
>
> ```bash
> export MLFLOW_S3_BUCKET=your-bucket-name
> export MODEL_ID=your-run-or-model-id
> ```
>
> For a fully local run without S3, point `--default-artifact-root` at a local folder instead and use the `web-services/` (non-MLflow) variant, which loads a pickled model directly.

### 3. Serve predictions

```bash
cd deployment/web-services
docker build -t taxi-duration-predictor .
docker run -p 9696:9696 taxi-duration-predictor
```

> Note: the Dockerfile expects a `lin_reg.bin` model file in this folder

### 4. Run the monitoring stack

```bash
cd taxi-monitoring
docker-compose up -d
python evidently_metrics_calculation.py
```

Then open Grafana at `http://localhost:3000` (default login `admin` / `admin`) to view the drift dashboard.

## Data

This project uses NYC green taxi trip records (public dataset, [TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)). `notebooks/duration-prediction.py` downloads the required months directly from the public TLC data URL, so no manual download is needed to train a model.

## Results

- Model: XGBoost (tuned via Hyperopt)
- Validation RMSE: *6.43*