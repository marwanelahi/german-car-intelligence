import numpy as np
import pandas as pd

CATEGORY_TARGET_ENCODED = ["brand", "model"]
CATEGORY_ONE_HOT = ["fuel_type", "transmission_type"]
NUMERIC = [
    "age", "power_ps", "mileage_km", "mileage_per_year",
    "log_mileage", "log_power", "consumption_l_100km", "co2_g_km",
]
FEATURES = CATEGORY_TARGET_ENCODED + CATEGORY_ONE_HOT + NUMERIC


def build_features(df):
    X = pd.DataFrame(index=df.index)
    X["brand"] = df["brand"].astype(str)
    X["model"] = df["model"].astype(str)
    X["fuel_type"] = df["fuel_type"].astype(str)
    X["transmission_type"] = df["transmission_type"].astype(str)
    X["age"] = df["age"].astype(float)
    X["power_ps"] = df["power_ps"].astype(float)
    X["mileage_km"] = df["mileage_km"].astype(float)
    X["mileage_per_year"] = X["mileage_km"] / (X["age"] + 1)
    X["log_mileage"] = np.log1p(X["mileage_km"])
    X["log_power"] = np.log(X["power_ps"])
    consumption = df["consumption_l_100km"].astype(float)
    X["consumption_l_100km"] = consumption.where(consumption <= 30)
    co2 = df["co2_g_km"].astype(float)
    X["co2_g_km"] = co2.where(co2 <= 400)
    return X[FEATURES]
