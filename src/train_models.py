import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src.features import CATEGORY_ONE_HOT, CATEGORY_TARGET_ENCODED, NUMERIC, build_features

SEED = 42
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)


def get_metrics(y_true, y_pred):
    error = y_pred - y_true
    ape = np.abs(error) / y_true
    return {
        "MAE_eur": round(float(np.mean(np.abs(error))), 0),
        "RMSE_eur": round(float(np.sqrt(np.mean(error ** 2))), 0),
        "MdAPE_pct": round(float(np.median(ape) * 100), 1),
        "within_10pct": round(float(np.mean(ape <= 0.10) * 100), 1),
        "within_20pct": round(float(np.mean(ape <= 0.20) * 100), 1),
        "R2": round(float(r2_score(y_true, y_pred)), 3),
    }


def baseline_predictions(train, other):
    global_median = train["price_eur"].median()

    brand_median = other.set_index("brand").index.map(
        train.groupby("brand")["price_eur"].median()
    )

    model_keys = pd.MultiIndex.from_frame(other[["brand", "model"]])
    model_lookup = train.groupby(["brand", "model"])["price_eur"].median()
    model_median = pd.Series(model_lookup.reindex(model_keys).to_numpy(), index=other.index)
    model_median = model_median.fillna(pd.Series(brand_median, index=other.index))
    model_median = model_median.fillna(global_median)

    year_keys = pd.MultiIndex.from_frame(other[["brand", "model", "year"]])
    year_lookup = train.groupby(["brand", "model", "year"])["price_eur"].median()
    model_year = pd.Series(year_lookup.reindex(year_keys).to_numpy(), index=other.index)
    model_year = model_year.fillna(model_median)

    return {
        "Baseline: global median": np.full(len(other), global_median),
        "Baseline: median of same brand and model": model_median.to_numpy(),
        "Baseline: median of same brand, model and year": model_year.to_numpy(),
    }


def make_pipeline(estimator, scale):
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    preprocessor = ColumnTransformer(
        [
            ("target", TargetEncoder(target_type="continuous", random_state=SEED), CATEGORY_TARGET_ENCODED),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORY_ONE_HOT),
            ("num", Pipeline(numeric_steps), NUMERIC),
        ],
        sparse_threshold=0,
    )
    return Pipeline([("prep", preprocessor), ("model", estimator)])



def main():
    df = pd.read_csv("data/clean.csv")
    train_val, test = train_test_split(df, test_size=0.15, random_state=SEED)
    train, val = train_test_split(train_val, test_size=0.1765, random_state=SEED)
    print(f"Rows: train {len(train)}, validation {len(val)}, test {len(test)}")

    X_train, X_val, X_test = build_features(train), build_features(val), build_features(test)
    y_train_log = np.log(train["price_eur"])

    rows = []
    for name, pred in baseline_predictions(train, val).items():
        rows.append({"model": name, **get_metrics(val["price_eur"].to_numpy(), pred)})

    candidates = {
        "Ridge (linear)": make_pipeline(Ridge(alpha=1.0), scale=True),
        "Random Forest": make_pipeline(
            RandomForestRegressor(n_estimators=120, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=SEED),
            scale=False,
        ),
        "HistGradientBoosting": make_pipeline(
            HistGradientBoostingRegressor(
                max_iter=600, learning_rate=0.08, max_leaf_nodes=63,
                early_stopping=True, validation_fraction=0.1, n_iter_no_change=30, random_state=SEED,
            ),
            scale=False,
        ),
    }

    fitted = {}
    for name, pipe in candidates.items():
        start = time.time()
        print("Training", name, "...")
        pipe.fit(X_train, y_train_log)
        pred = np.exp(pipe.predict(X_val))
        rows.append({"model": name, **get_metrics(val["price_eur"].to_numpy(), pred)})
        fitted[name] = pipe
        print(f"  done in {time.time() - start:.0f} s")

    table = pd.DataFrame(rows)
    os.makedirs("reports", exist_ok=True)
    table.to_csv("reports/model_comparison_validation.csv", index=False)
    print()
    print("=== Validation results (lower MAE is better) ===")
    print(table.to_string(index=False))

    best_name = table[table["model"].isin(fitted)].sort_values("MAE_eur").iloc[0]["model"]
    print()
    print("Best model on validation:", best_name)

    best = fitted[best_name]
    test_true = test["price_eur"].to_numpy()
    test_pred = np.exp(best.predict(X_test))
    test_rows = [{"model": "TEST: " + best_name, **get_metrics(test_true, test_pred)}]
    for name, pred in baseline_predictions(train, test).items():
        test_rows.append({"model": "TEST: " + name, **get_metrics(test_true, pred)})
    test_table = pd.DataFrame(test_rows)
    print()
    print("=== Final test results (used once) ===")
    print(test_table.to_string(index=False))

    os.makedirs("models", exist_ok=True)
    joblib.dump(best, "models/best_model.joblib")
    test_table.to_csv("reports/final_test_results.csv", index=False)
    with open("reports/final_test_results.json", "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "test": test_rows}, f, indent=2)
    print("Saved the model to models/best_model.joblib")

if __name__ == "__main__":
    main()
