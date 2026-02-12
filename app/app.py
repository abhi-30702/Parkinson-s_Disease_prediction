from flask import Flask, render_template, request
import numpy as np
import pickle
import os

app = Flask(__name__)

MODEL_PATH = "D:/Parkinson_prediction/src/models/svm_model.pkl"
SCALER_PATH = "D:/Parkinson_prediction/src/models/scaler.pkl"

if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    raise FileNotFoundError("Model or Scaler not found. Train the model first.")

model = pickle.load(open(MODEL_PATH, "rb"))
scaler = pickle.load(open(SCALER_PATH, "rb"))

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    values = None

    if request.method == "POST":
        try:
        
            features = [float(request.form[f"f{i}"]) for i in range(1, 23)]
            values = features  

            input_array = np.array(features).reshape(1, -1)
            input_scaled = scaler.transform(input_array)

            result = model.predict(input_scaled)[0]
            prob = model.predict_proba(input_scaled)[0][result]

            if result == 1:
                prediction = "Parkinson's Disease Detected"
            else:
                prediction = "Healthy Person"

            confidence = round(prob * 100, 2)

        except Exception as e:
            prediction = "Error in input values"

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        values=values
    )

if __name__ == "__main__":
    app.run(debug=True)
