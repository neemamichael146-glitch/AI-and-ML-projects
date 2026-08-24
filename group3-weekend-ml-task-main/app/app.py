from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("/home/abel/GPTField/Abel/group3-ml-weekend-task/notebooks/crop_disease_model.pkl")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    input_data = pd.DataFrame([{
        "temperature": data["temperature"],
        "humidity": data["humidity"],
        "soil_moisture": data["soil_moisture"],
        "rainfall": data["rainfall"]
    }])

    prediction = model.predict(input_data)[0]

    result = "Diseased" if prediction == 1 else "Healthy"

    return jsonify({
        "prediction": int(prediction),
        "result": result
    })


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Agricultural Disease Detection API is running"
    })


if __name__ == "__main__":
    app.run(debug=True)