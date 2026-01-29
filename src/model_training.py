import os
import pickle
import pandas as pd
import numpy as np

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from data_preprocessing import load_dataset, separate_features_target, scale_features

def train_svm_model(data_path: str, model_path: str, scaler_path: str):
    print("Loading dataset...")
    data = load_dataset(data_path)

    print("Separating features and target...")
    X, y = separate_features_target(data)

    print("Scaling features...")
    X_scaled, scaler = scale_features(X)

    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Training SVM model...")
    model = SVC(kernel="linear", probability=True)
    model.fit(X_train, y_train)

    print("Evaluating model...")
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f}\n")

    print("Classification Report:\n")
    print(classification_report(y_test, y_pred))

    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    pickle.dump(model, open(model_path, "wb"))
    pickle.dump(scaler, open(scaler_path, "wb"))

    print("\nModel and Scaler saved successfully.")

if __name__ == "__main__":

    DATA_PATH = "D:/Parkinson_prediction/data/raw/parkinsons.csv"
    MODEL_PATH = "models/svm_model.pkl"
    SCALER_PATH = "models/scaler.pkl"

    train_svm_model(DATA_PATH, MODEL_PATH, SCALER_PATH)
