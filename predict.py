"""
California Housing Price Prediction — Inference Script
Loads the saved model and predicts on sample inputs.
"""

import numpy as np
import pandas as pd
import joblib
import os


def load_model(path="models/best_model.pkl"):
    """Load the saved model artifact."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at {path}. Run train.py first."
        )
    return joblib.load(path)


def predict(samples: pd.DataFrame):
    """Run predictions on a DataFrame of samples."""
    artifact = load_model()
    model = artifact["model"]
    scaler = artifact["scaler"]
    feature_names = artifact["feature_names"]
    model_name = artifact["model_name"]

    # Ensure column order matches training
    samples = samples[feature_names]

    if model_name == "LinearRegression":
        samples_scaled = scaler.transform(samples)
        preds = model.predict(samples_scaled)
    else:
        preds = model.predict(samples)

    return preds


def main():
    """Demonstrate prediction on sample inputs."""
    # Sample input — realistic California housing feature values
    sample_data = pd.DataFrame(
        [
            {
                "MedInc": 8.3252,
                "HouseAge": 41.0,
                "AveRooms": 6.984,
                "AveBedrms": 1.024,
                "Population": 322.0,
                "AveOccup": 2.556,
                "Latitude": 37.88,
                "Longitude": -122.23,
                "rooms_per_household": 6.984 / 2.556,
                "bedrooms_ratio": 1.024 / 6.984,
                "population_per_household": 322.0 / 2.556,
            },
            {
                "MedInc": 3.5,
                "HouseAge": 20.0,
                "AveRooms": 5.0,
                "AveBedrms": 1.1,
                "Population": 1500.0,
                "AveOccup": 3.0,
                "Latitude": 34.05,
                "Longitude": -118.25,
                "rooms_per_household": 5.0 / 3.0,
                "bedrooms_ratio": 1.1 / 5.0,
                "population_per_household": 1500.0 / 3.0,
            },
        ]
    )

    predictions = predict(sample_data)

    print("California Housing Price Predictions")
    print("=" * 50)
    print(f"(prices in $100,000s)\n")

    for i, pred in enumerate(predictions):
        print(f"Sample {i + 1}: ${pred * 100_000:,.0f}  (raw: {pred:.4f})")


if __name__ == "__main__":
    main()
