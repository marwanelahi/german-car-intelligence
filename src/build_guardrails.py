import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from src.features import build_features

SEED = 42
MODEL_PATH = "models/compact_experimental.joblib"
OUTPUT_PATH = "models/guardrails.json"

REFERENCE_YEAR = 2023
YEAR_RANGE = (1995, 2023)
MILEAGE_MAX_KM = 500_000
LOW_CONFIDENCE_BELOW = 5      # brand/model seen fewer times than this in training
CAUTION_BELOW = 20            # brand/model seen fewer times than this in training
OLD_CAR_AGE = 15
HIGH_MILEAGE_KM = 200_000
LOWER_Q, UPPER_Q = 0.10, 0.90  # 80% price range
TIERS = ["standard", "caution", "low_confidence"]


def assign_tiers(df, train_counts):
    keys = pd.MultiIndex.from_frame(df[["brand", "model"]])
    seen = train_counts.reindex(keys).fillna(0).to_numpy()
    age = df["age"].to_numpy()
    km = df["mileage_km"].to_numpy()
    tiers = np.select(
        [
            seen < LOW_CONFIDENCE_BELOW,
            (seen < CAUTION_BELOW) | (age >= OLD_CAR_AGE) | (km >= HIGH_MILEAGE_KM),
        ],
        ["low_confidence", "caution"],
        default="standard",
    )
    return tiers


def log_residuals(model, df):
    # log(actual) - log(predicted): positive means the model predicted too low
    pred_log = model.predict(build_features(df))
    return np.log(df["price_eur"].to_numpy()) - pred_log


def main():
    print("Loading data and recreating the split...")
    df = pd.read_csv("data/clean.csv")
    train_val, test = train_test_split(df, test_size=0.15, random_state=SEED)
    train, val = train_test_split(train_val, test_size=0.1765, random_state=SEED)
    train = train.reset_index(drop=True)
    val = val.reset_index(drop=True)
    test = test.reset_index(drop=True)

    train_counts = train.groupby(["brand", "model"]).size()

    model = joblib.load(MODEL_PATH)

    val_resid = log_residuals(model, val)
    test_resid = log_residuals(model, test)
    val_tiers = assign_tiers(val, train_counts)
    test_tiers = assign_tiers(test, train_counts)

    quantiles = {}
    summary_rows = []
    for tier in TIERS:
        v_mask = val_tiers == tier
        t_mask = test_tiers == tier
        lower = float(np.quantile(val_resid[v_mask], LOWER_Q))
        upper = float(np.quantile(val_resid[v_mask], UPPER_Q))
        quantiles[tier] = {"lower": lower, "upper": upper, "validation_rows": int(v_mask.sum())}
        val_cov = np.mean((val_resid[v_mask] >= lower) & (val_resid[v_mask] <= upper)) * 100
        test_cov = np.mean((test_resid[t_mask] >= lower) & (test_resid[t_mask] <= upper)) * 100
        summary_rows.append({
            "tier": tier,
            "val_rows": int(v_mask.sum()),
            "test_rows": int(t_mask.sum()),
            "range_low_x": round(float(np.exp(lower)), 3),
            "range_high_x": round(float(np.exp(upper)), 3),
            "val_coverage_pct": round(float(val_cov), 1),
            "test_coverage_pct": round(float(test_cov), 1),
        })

    known_models = {}
    for (brand, model_name), count in train_counts.items():
        known_models.setdefault(brand, {})[model_name] = int(count)

    guardrails = {
        "built_with": {"scikit_learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "dataset_note": "Germany Used Cars Dataset 2023. Estimates reflect 2023 listings, not today's market.",
        "reference_year": REFERENCE_YEAR,
        "year_range": list(YEAR_RANGE),
        "mileage_max_km": MILEAGE_MAX_KM,
        "power_ps_range": [float(train["power_ps"].min()), float(train["power_ps"].max())],
        "consumption_max_valid": 30,
        "co2_max_valid": 400,
        "fuel_types": sorted(train["fuel_type"].unique().tolist()),
        "transmission_types": sorted(train["transmission_type"].unique().tolist()),
        "thresholds": {
            "low_confidence_below_count": LOW_CONFIDENCE_BELOW,
            "caution_below_count": CAUTION_BELOW,
            "old_car_age_years": OLD_CAR_AGE,
            "high_mileage_km": HIGH_MILEAGE_KM,
        },
        "interval": {
            "lower_quantile": LOWER_Q,
            "upper_quantile": UPPER_Q,
            "log_residual_quantiles": quantiles,
        },
        "known_models": known_models,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(guardrails, f, indent=2)

    pd.set_option("display.width", 200)
    print("\n=== Price range per confidence level ===")
    print("(range = prediction x range_low_x  to  prediction x range_high_x)")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nBrands: {len(known_models)}, brand/model combinations: {len(train_counts)}")
    print(f"Fuel types: {guardrails['fuel_types']}")
    print(f"Transmission types: {guardrails['transmission_types']}")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
