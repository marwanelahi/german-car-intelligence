import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.features import build_features
from src.train_models import get_metrics

SEED = 42
MODEL_PATH = "models/compact_experimental.joblib"
OUTPUT_PATH = "reports/segment_audit.csv"
MIN_ROWS = 200  # smallest group size we trust for brand ranking


def summarize(group_type, group, actual, predicted):
    pct_error = np.abs(predicted - actual) / actual
    return {
        "group_type": group_type,
        "group": str(group),
        "rows": len(actual),
        "mae_eur": round(float(np.mean(np.abs(predicted - actual))), 0),
        "mdape_pct": round(float(np.median(pct_error) * 100), 1),
        "within_10pct": round(float(np.mean(pct_error <= 0.10) * 100), 1),
        "within_20pct": round(float(np.mean(pct_error <= 0.20) * 100), 1),
        "median_ratio": round(float(np.median(predicted / actual)), 3),
        "mean_signed_error_eur": round(float(np.mean(predicted - actual)), 0),
    }


def add_segment(rows, group_type, labels, actual, predicted, order=None):
    labels = pd.Series(np.asarray(labels, dtype=object))
    values = order if order is not None else sorted(labels.dropna().unique())
    for value in values:
        mask = (labels == value).to_numpy()
        if mask.sum() > 0:
            rows.append(summarize(group_type, value, actual[mask], predicted[mask]))


def binned(series, bins, labels):
    return pd.cut(series, bins=bins, labels=labels, right=False).astype(object).to_numpy()


def main():
    print("Loading data and recreating the split...")
    df = pd.read_csv("data/clean.csv")
    train_val, test = train_test_split(df, test_size=0.15, random_state=SEED)
    train, val = train_test_split(train_val, test_size=0.1765, random_state=SEED)
    val = val.reset_index(drop=True)

    model = joblib.load(MODEL_PATH)
    actual = val["price_eur"].to_numpy()
    predicted = np.exp(model.predict(build_features(val)))

    print("Sanity check:", get_metrics(actual, predicted))

    rows = [summarize("overall", "all", actual, predicted)]

    add_segment(rows, "fuel_type", val["fuel_type"], actual, predicted)
    add_segment(rows, "transmission", val["transmission_type"], actual, predicted)

    age_labels = ["0-2", "3-5", "6-9", "10-14", "15-24", "25+"]
    add_segment(rows, "car_age_years",
                binned(val["age"], [-1, 3, 6, 10, 15, 25, 1000], age_labels),
                actual, predicted, age_labels)

    km_labels = ["<20k", "20k-60k", "60k-120k", "120k-200k", "200k+"]
    add_segment(rows, "mileage_km",
                binned(val["mileage_km"], [0, 20_000, 60_000, 120_000, 200_000, np.inf], km_labels),
                actual, predicted, km_labels)

    ps_labels = ["<100", "100-150", "150-200", "200-300", "300+"]
    add_segment(rows, "power_ps",
                binned(val["power_ps"], [0, 100, 150, 200, 300, np.inf], ps_labels),
                actual, predicted, ps_labels)

    cons_missing = np.where(build_features(val)["consumption_l_100km"].isna(), "missing", "present")
    co2_missing = np.where(build_features(val)["co2_g_km"].isna(), "missing", "present")
    add_segment(rows, "consumption_value", cons_missing, actual, predicted)
    add_segment(rows, "co2_value", co2_missing, actual, predicted)

    # How well-known is the brand+model combination in the training data?
    train_counts = train.groupby(["brand", "model"]).size()
    keys = pd.MultiIndex.from_frame(val[["brand", "model"]])
    seen = train_counts.reindex(keys).fillna(0).to_numpy()
    freq_labels = ["unseen (0)", "rare (1-4)", "some (5-19)", "common (20-99)", "very common (100+)"]
    add_segment(rows, "train_count_of_brand_model",
                binned(pd.Series(seen), [0, 1, 5, 20, 100, np.inf], freq_labels[1:]) if False else
                np.select(
                    [seen == 0, seen < 5, seen < 20, seen < 100],
                    freq_labels[:4], default=freq_labels[4]),
                actual, predicted, freq_labels)

    # Brands: largest ones, plus the worst ones among brands with enough rows
    brand_rows = []
    add_segment(brand_rows, "brand", val["brand"], actual, predicted)
    brand_df = pd.DataFrame(brand_rows)
    big = brand_df[brand_df["rows"] >= MIN_ROWS]
    largest = big.sort_values("rows", ascending=False).head(12)
    worst = big.sort_values("mdape_pct", ascending=False).head(8)
    brand_df = pd.concat([largest, worst]).drop_duplicates(subset="group")
    rows.extend(brand_df.to_dict("records"))

    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_PATH, index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    show = ["group", "rows", "mae_eur", "mdape_pct", "within_10pct", "within_20pct",
            "median_ratio", "mean_signed_error_eur"]
    for group_type in table["group_type"].unique():
        print(f"\n=== {group_type} ===")
        print(table[table["group_type"] == group_type][show].to_string(index=False))

    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
