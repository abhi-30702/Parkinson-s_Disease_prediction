import pickle
import numpy as np
import os

MODEL_PATH = "models/svm_model.pkl"
SCALER_PATH = "models/scaler.pkl"

if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    raise FileNotFoundError("Model or scaler file not found. Train the model first.")

model = pickle.load(open(MODEL_PATH, "rb"))
scaler = pickle.load(open(SCALER_PATH, "rb"))

def predict_parkinsons(input_features):

    if len(input_features) != 22:
        raise ValueError("Input must contain exactly 22 features.")

    input_array = np.array(input_features).reshape(1, -1)

    input_scaled = scaler.transform(input_array)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][prediction]

    if prediction == 1:
        return "Parkinson's Detected", probability
    else:
        return "Healthy", probability

if __name__ == "__main__":

    sample_input = [
        119.992, 157.302, 74.997, 0.00784, 0.00007, 0.00370, 0.00554,
        0.01109, 0.04374, 0.426, 0.02182, 0.03130, 0.02971,
        0.06545, 0.02211, 21.033, 0.414783, 0.815285,
        -4.813031, 0.266482, 2.301442, 0.284654
    ]

    result, confidence = predict_parkinsons(sample_input)
    print("Prediction:", result)
    print("Confidence:", round(confidence * 100, 2), "%")
