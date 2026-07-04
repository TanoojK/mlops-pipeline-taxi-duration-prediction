import datetime
import time
import random
import logging
import pandas as pd
import psycopg
import joblib

from prefect import task, flow

from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset, DataSummaryPreset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")

SEND_TIMEOUT = 10
rand = random.Random()

create_table_statement = """
drop table if exists dummy_metrics;
create table dummy_metrics(
    timestamp timestamp,
    prediction_drift float,
    num_drifted_columns integer,
    share_missing_values float
)
"""

# Load data + model
reference_data = pd.read_parquet("data/reference.parquet")

with open("models/lin_reg.bin", "rb") as f_in:
    model = joblib.load(f_in)

raw_data = pd.read_parquet("data/green_tripdata_2022-02.parquet")

begin = datetime.datetime(2022, 2, 1, 0, 0)

num_features = ["passenger_count", "trip_distance", "fare_amount", "total_amount"]
cat_features = ["PULocationID", "DOLocationID"]

# ✅ DataDefinition (now correctly used)
data_definition = DataDefinition(
    numerical_columns=num_features,
    categorical_columns=cat_features
)

report = Report(metrics=[
    DataDriftPreset(),
    DataSummaryPreset()
])


@task
def prep_db():
    with psycopg.connect(
        "host=localhost port=5432 user=postgres password=example",
        autocommit=True
    ) as conn:
        res = conn.execute("SELECT 1 FROM pg_database WHERE datname='test'")
        if len(res.fetchall()) == 0:
            conn.execute("create database test;")

    with psycopg.connect(
        "host=localhost port=5432 dbname=test user=postgres password=example",
        autocommit=True
    ) as conn:
        conn.execute(create_table_statement)


@task
def calculate_metrics_postgresql(i, conn):
    current_data = raw_data[
        (raw_data.lpep_pickup_datetime >= (begin + datetime.timedelta(i))) &
        (raw_data.lpep_pickup_datetime < (begin + datetime.timedelta(i + 1)))
    ].copy()

    current_data["prediction"] = model.predict(
        current_data[num_features + cat_features].fillna(0)
    )

    # -------------------------
    # ✅ ADD PREDICTION (reference) → FIXES SCHEMA ERROR
    # -------------------------
    reference_data_local = reference_data.copy()
    reference_data_local["prediction"] = model.predict(
        reference_data_local[num_features + cat_features].fillna(0)
    )

    reference_dataset = Dataset.from_pandas(
        reference_data_local,
        data_definition=data_definition
    )

    current_dataset = Dataset.from_pandas(
        current_data,
        data_definition=data_definition
    )

    result = report.run(
        reference_data=reference_dataset,
        current_data=current_dataset,
    )

    result = result.dict()

    drift_result = result["metrics"][0]["value"]
    missing_result = result["metrics"][1]["value"]

    prediction_drift = drift_result.get("dataset_drift", 0.0)
    num_drifted_columns = sum(
    1
    for col, v in drift_result.get("drift_by_columns", {}).items()
    if v.get("drift_detected", False)
)
    share_missing_values = float(missing_result)

    with conn.cursor() as curr:
        curr.execute(
            """
            INSERT INTO dummy_metrics
            (timestamp, prediction_drift, num_drifted_columns, share_missing_values)
            VALUES (%s, %s, %s, %s)
            """,
            (
                begin + datetime.timedelta(i),
                prediction_drift,
                num_drifted_columns,
                share_missing_values
            )
        )


@flow
def batch_monitoring_backfill():
    prep_db()

    last_send = datetime.datetime.now() - datetime.timedelta(seconds=10)

    with psycopg.connect(
        "host=localhost port=5432 dbname=test user=postgres password=example",
        autocommit=True
    ) as conn:

        for i in range(0, 27):

            calculate_metrics_postgresql(i, conn)

            new_send = datetime.datetime.now()
            seconds_elapsed = (new_send - last_send).total_seconds()

            if seconds_elapsed < SEND_TIMEOUT:
                time.sleep(SEND_TIMEOUT - seconds_elapsed)

            while last_send < new_send:
                last_send += datetime.timedelta(seconds=10)

            logging.info("data sent")


if __name__ == "__main__":
    batch_monitoring_backfill()