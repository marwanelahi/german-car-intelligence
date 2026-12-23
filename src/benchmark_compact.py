import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from src.features import build_features
from src.train_models import get_metrics, make_pipeline

SEED = 42


def main():
    print("Loading dataset...")
    df = pd.read_csv("data/clean.csv")

    train_val, test = train_test_split(
        df, test_size=0.15, random_state=SEED
    )
    train, val = train_test_split(
        train_val, test_size=0.1765, random_state=SEED
    )

    print(f"Training rows: {len(train)}")
    print(f"Validation rows: {len(val)}")

    X_train = build_features(train)
    X_val = build_features(val)
    y_train = np.log(train["price_eur"])

    model = make_pipeline(
        RandomForestRegressor(
            n_estimators=80,
            min_samples_leaf=5,
            max_features=0.5,
            n_jobs=-1,
            random_state=SEED,
        ),
        scale=False,
    )

    print("Training compact experimental model...")
    start = time.time()
    model.fit(X_train, y_train)
    print(f"Training time: {time.time() - start:.1f} seconds")

    predictions = np.exp(model.predict(X_val))

    metrics = get_metrics(
        val["price_eur"].to_numpy(),
        predictions,
    )

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    output_model = "models/compact_experimental.joblib"
    joblib.dump(model, output_model, compress=3)

    size_mb = os.path.getsize(output_model) / (1024 ** 2)

    print("\n===== COMPACT MODEL RESULTS =====")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print(f"\nCompressed file size: {size_mb:.2f} MB")

    pd.DataFrame([metrics]).to_csv(
        "reports/compact_experimental_results.csv",
        index=False,
    )

    print("\nExperimental model saved:", output_model)


if __name__ == "__main__":
    main()
