
from importlib.resources import path

from os import path

import pandas as pd
import numpy as np
import pickle 
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import root_mean_squared_error

import xgboost as xgb
from hyperopt import fmin, tpe, hp, STATUS_OK, Trials
from hyperopt.pyll import scope

import mlflow
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("my-first-experiment")


model_path = Path('../models')
model_path.mkdir(exist_ok=True)


def read_dataframe(year,month):
    filename = f"https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_{year}-{month:02d}.parquet"
    if filename.endswith('.csv'):
        df = pd.read_csv(filename)

        df.lpep_dropoff_datetime = pd.to_datetime(df.lpep_dropoff_datetime)
        df.lpep_pickup_datetime = pd.to_datetime(df.lpep_pickup_datetime)
    elif filename.endswith('.parquet'):
        df = pd.read_parquet(filename)

    df['duration'] = df.lpep_dropoff_datetime - df.lpep_pickup_datetime
    df.duration = df.duration.apply(lambda td: td.total_seconds() / 60)

    df = df[(df.duration >= 1) & (df.duration <= 60)]

    categorical = ['PULocationID', 'DOLocationID']
    df[categorical] = df[categorical].astype(str)
    
    df['PU_DO'] = df['PULocationID'] + '_' + df['DOLocationID']
    
    return df


def create_X(df, dv= None):
    categorical = ['PU_DO'] #'PULocationID', 'DOLocationID']
    numerical = ['trip_distance']
    dicts = df[categorical + numerical].to_dict(orient='records')

    if dv is None:
        dv = DictVectorizer(sparse=True)
        X = dv.fit_transform(dicts)
    else:
        X = dv.transform(dicts)

    return X, dv

def train_model(X_train, y_train, X_val, y_val,dv):
    with mlflow.start_run() as run:

        train = xgb.DMatrix(X_train, label=y_train)
        valid = xgb.DMatrix(X_val, label=y_val)

        best_params = {
            "learning_rate": 0.4170249128893336,
            "max_depth": 67,
            "min_child_weight": 1.4258375635131928,
            "objective": "reg:squarederror",
            "reg_alpha": 0.011913855589993184,
            "reg_lambda": 0.21843927965024562,
            "seed": 25
        }

        mlflow.set_tag("model", "xgboost")
        mlflow.log_params(best_params)
        booster_02 = xgb.train(
                    params=best_params,
                    dtrain=train,
                    num_boost_round=10,
                    evals=[(valid, "validation")],
                    early_stopping_rounds=50
        )

        y_pred_02 = booster_02.predict(valid)
        rmse_02 = root_mean_squared_error(y_val, y_pred_02)
        mlflow.log_metric("rmse", rmse_02)  
        print(rmse_02)
        
        with open("../models/xgb_model.bin", 'wb') as f_out:
            pickle.dump((dv, booster_02), f_out)
        
        mlflow.log_artifact(local_path="../models/xgb_model.bin", artifact_path='xgb_model')
        mlflow.xgboost.log_model(booster_02, name='xgb_model_mlflow')

    return run.info.run_id

def run(year, month):
    df_train = read_dataframe(year=year, month=month)
    next_month = month + 1 if month < 12 else 1
    next_year = year if month < 12 else year + 1
    df_val = read_dataframe(year=next_year, month=next_month)

    X_train, dv = create_X(df_train)
    X_val, dv = create_X(df_val, dv)

    target = 'duration'
    y_train = df_train[target].values
    y_val = df_val[target].values

    run_id = train_model(X_train, y_train, X_val, y_val,dv)
    return run_id
    
if __name__ == '__main__':
    
    # use argparse to get the year and month from the command line
    import argparse
    parser = argparse.ArgumentParser("Training a model")
    parser.add_argument("--year", type=int, default=2021,help ="Year of the data to be used for training")
    parser.add_argument("--month", type=int, default=1,help ="Month of the data to be used for training")
    args = parser.parse_args()
    
    run_id = run(year=args.year, month=args.month)
    
    with open('../models/run_id.txt', 'w') as f:
        print("run_id =", run_id)
        print(type(run_id))
        f.write(run_id)
    
    print(f"Run ID saved: {run_id}")