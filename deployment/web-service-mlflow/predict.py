import os 
import pickle
from flask import Flask, request, jsonify
import mlflow
from mlflow.tracking import MlflowClient  



#MLFLOW_TRACKING_URI = "http://localhost:5000"
#mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
MODEL_ID = os.getenv("MODEL_ID", "m-6af615a636ac486baaf64c89a08f1880")
S3_BUCKET = os.getenv("MLFLOW_S3_BUCKET", "your-mlflow-artifacts-bucket")

mlflow.set_experiment("green-taxi-experiment")

logged_model = f"s3://{S3_BUCKET}/2/models/{MODEL_ID}/artifacts"
model = mlflow.pyfunc.load_model(logged_model)
    
def prepare_features(ride):
    features = {}
    features['PU_DO'] = f"{ride['PUlocationID']}_{ride['DOlocationID']}"
    features['trip_distance'] = ride['trip_distance']
    return features
    
def predict(features):
    preds = model.predict([features])
    return float(preds[0])

app = Flask("duration-prediction")

@app.route("/predict", methods=["POST"])
def predict_endpount():
    ride = request.get_json()
    
    features = prepare_features(ride)
    pred = predict(features)
    
    result = {
        "duration": pred,
        "model_version": MODEL_ID
        }
    
    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=9696)