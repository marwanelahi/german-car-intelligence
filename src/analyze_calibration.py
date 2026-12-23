import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.features import build_features
from src.train_models import get_metrics

SEED = 42
MODEL_PATH = "models/compact_experimental.joblib"
OUTPUT_PATH = "reports/calibration_analysis.csv"

BINS = [0, 5_000, 10_000, 20_000, 35_000, 60_000, np.inf]
LABELS = ["<5k", "5k-10k", "10k-20k", "20k-35k", "35k-60k", "60k+"]


def summarize(group_type, group, actual, predicted):
    error = predicted - actual
    pct_error = np.abs(error) / actual
    return {
        "group_type": group_type,
        "group": group,
        "rows": len(actual),
        "mean_actual_eur": round(float(np.mean(actual)), 1),
        "mean_predicted_eur": round(float(np.mean(predicted)), 1),
        "median_actual_eur": round(float(np.median(actual)), 1),
        "median_predicted_eur": round(float(np.median(predicted)), 1),
        "mean_ratio_pred_to_actual": round(float(np.mean(predicted / actual)), 4),
        "median_ratio_pred_to_actual": round(float(np.median(predicted / actual)), 4),
        "mean_signed_error_eur": round(float(np.mean(error)), 1),
        "median_signed_error_eur": round(float(np.median(error)), 1),
        "mae_eur": round(float(np.mean(np.abs(error))), 1),
        "mdape_pct": round(float(np.median(pct_error) * 100), 2),
        "within_10pct": round(float(np.mean(pct_error <= 0.10) * 100), 1),
    }


def main():
    print("Loading data and recreating the validation split...")
    df = pd.read_csv("data/clean.csv")
    train_val, test = train_test_split(df, test_size=0.15, random_state=SEED)
    train, val = train_test_split(train_val, test_size=0.1765, random_state=SEED)
    print(f"Validation rows: {len(val)}")

    print("Loading compact model...")
    model = joblib.load(MODEL_PATH)

    X_val = build_features(val)
    actual = val["price_eur"].to_numpy()
    log_pred = model.predict(X_val)
    predicted = np.exp(log_pred)

    print("\nSanity check (should match the compact benchmark: MAE ~3,308, R2 ~0.920):")
    for key, value in get_metrics(actual, predicted).items():
        print(f"  {key}: {value}")

    rows = [summarize("overall", "all validation rows", actual, predicted)]

    actual_bin = pd.cut(actual, bins=BINS, labels=LABELS, right=False)
    for label in LABELS:
        mask = np.asarray(actual_bin == label)
        if mask.sum() > 0:
            rows.append(summarize("by_actual_price", label, actual[mask], predicted[mask]))

    pred_bin = pd.cut(predicted, bins=BINS, labels=LABELS, right=False)
    for label in LABELS:
        mask = np.asarray(pred_bin == label)
        if mask.sum() > 0:
            rows.append(summarize("by_predicted_price", label, actual[mask], predicted[mask]))

    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_PATH, index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    show = [
        "group", "rows", "mean_actual_eur", "mean_predicted_eur",
        "median_ratio_pred_to_actual", "mean_signed_error_eur", "mae_eur", "mdape_pct",
    ]
    for group_type in ["overall", "by_actual_price", "by_predicted_price"]:
        print(f"\n=== {group_type} ===")
        print(table[table["group_type"] == group_type][show].to_string(index=False))

    log_resid = log_pred - np.log(actual)
    print("\n=== Log-space residuals (predicted log price minus actual log price) ===")
    print(f"Mean log residual:   {log_resid.mean():+.4f}")
    print(f"Median log residual: {np.median(log_resid):+.4f}")
    print(f"Std of log residual: {log_resid.std():.4f}")
    print(f"exp(std^2 / 2) = {np.exp(log_resid.var() / 2):.4f}  (reference only, NOT applied)")

    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
