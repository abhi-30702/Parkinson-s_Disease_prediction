import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os


def load_dataset(file_path: str) -> pd.DataFrame:
    if not os.path.exists(file_path):
        raise FileNotFoundError("Dataset file not found!")

    data = pd.read_csv(file_path)
    return data


def check_missing_values(data: pd.DataFrame) -> None:
    missing = data.isnull().sum()
    print("\nMissing Values:\n", missing)


def separate_features_target(data: pd.DataFrame):
    X = data.drop(['name', 'status'], axis=1)
    y = data['status']
    return X, y


def scale_features(X: pd.DataFrame):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )


def save_processed_data(X_scaled: np.ndarray, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, X_scaled)
    print("Processed data saved successfully.")

if __name__ == "__main__":

    DATA_PATH = "D:/Parkinson_prediction/data/raw/parkinsons.csv"
    OUTPUT_PATH = "data/processed/scaled_features.npy"

    print("Loading dataset...")
    dataset = load_dataset(DATA_PATH)

    print("Dataset Shape:", dataset.shape)
    print(dataset.head())

    check_missing_values(dataset)

    print("\nSeparating features and target...")
    X, y = separate_features_target(dataset)

    print("Scaling features...")
    X_scaled, scaler = scale_features(X)

    print("Splitting data...")
    X_train, X_test, y_train, y_test = split_data(X_scaled, y)

    save_processed_data(X_scaled, OUTPUT_PATH)

    print("\nData preprocessing completed successfully.")
