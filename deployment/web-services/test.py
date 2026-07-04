import requests

ride = {
    "PUlocationID": 13,
    "DOlocationID": 25,
    "trip_distance": 24
}
url = "http://localhost:9696/predict"
response = requests.post(url, json=ride)

print("Status code:", response.status_code)
print("Raw response:", response.text)