import pickle
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from data_preprocessing import load_dataset, separate_features_target, scale_features


def evaluate_model(data_path: str, model_path: str, scaler_path: str):

    print("Loading dataset...")
    data = load_dataset(data_path)

    print("Separating features and target...")
    X, y = separate_features_target(data)

    print("Loading scaler...")
    scaler = pickle.load(open(scaler_path, "rb"))
    X_scaled = scaler.transform(X)

    print("Loading trained model...")
    model = pickle.load(open(model_path, "rb"))

    print("Making predictions...")
    y_pred = model.predict(X_scaled)

    print("\nEvaluation Metrics:")
    print(f"Accuracy  : {accuracy_score(y, y_pred):.4f}")
    print(f"Precision : {precision_score(y, y_pred):.4f}")
    print(f"Recall    : {recall_score(y, y_pred):.4f}")
    print(f"F1 Score  : {f1_score(y, y_pred):.4f}")

    print("\nClassification Report:\n")
    print(classification_report(y, y_pred))

    print("Confusion Matrix:\n")
    print(confusion_matrix(y, y_pred))

if __name__ == "__main__":

    DATA_PATH = "D:/Parkinson_prediction/data/raw/parkinsons.csv"
    MODEL_PATH = "models/svm_model.pkl"
    SCALER_PATH = "models/scaler.pkl"

    evaluate_model(DATA_PATH, MODEL_PATH, SCALER_PATH)
