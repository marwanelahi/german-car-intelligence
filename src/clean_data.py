import os

import pandas as pd

RAW_PATH = "data/data.csv"
CLEAN_PATH = "data/clean.csv"
REPORT_PATH = "reports/cleaning_report.txt"

REFERENCE_YEAR = 2023          # the dataset covers cars up to 2023
YEAR_RANGE = (1995, 2023)
PRICE_RANGE = (500, 500_000)   # below 500 is usually wrong or parts, above is rare supercars
POWER_PS_RANGE = (30, 1000)
MILEAGE_RANGE = (0, 500_000)

log = []


def apply_rule(df, keep, description):
    removed = int((~keep).sum())
    log.append((description, removed))
    print(f"{description}: removed {removed}")
    return df[keep].copy()


def first_number(series):
    text = series.astype("string").str.replace(",", ".", regex=False)
    return pd.to_numeric(text.str.extract(r"^\s*(\d+(?:\.\d+)?)")[0], errors="coerce")


df = pd.read_csv(RAW_PATH).drop(columns=["Unnamed: 0"])
start_rows = len(df)
print("Rows at start:", start_rows)

for col in ["year", "price_in_euro", "power_kw", "power_ps"]:
    df[col + "_num"] = pd.to_numeric(df[col], errors="coerce")

broken = (
    (df["year_num"].isna() & df["year"].notna())
    | (df["price_in_euro_num"].isna() & df["price_in_euro"].notna())
    | (df["power_kw_num"].isna() & df["power_kw"].notna())
    | (df["power_ps_num"].isna() & df["power_ps"].notna())
)
df = apply_rule(df, ~broken, "Broken rows: text in year, price or power")
df = apply_rule(df, ~df["fuel_type"].str.contains(r"\d", na=True), "Broken rows: number in fuel type")

fill = df["power_ps_num"].isna() & df["power_kw_num"].notna()
df.loc[fill, "power_ps_num"] = (df.loc[fill, "power_kw_num"] * 1.35962).round()
log.append(("Power in PS filled from kW (rows changed, not removed)", int(fill.sum())))
print("Power in PS filled from kW:", int(fill.sum()))

df = apply_rule(df, df["power_ps_num"].notna(), "No engine power")
df = apply_rule(df, df["mileage_in_km"].notna(), "No mileage")
df = apply_rule(df, df["year_num"].between(*YEAR_RANGE), f"Year outside {YEAR_RANGE}")
df = apply_rule(df, df["price_in_euro_num"].between(*PRICE_RANGE), f"Price outside {PRICE_RANGE}")
df = apply_rule(df, df["power_ps_num"].between(*POWER_PS_RANGE), f"Power outside {POWER_PS_RANGE} PS")
df = apply_rule(df, df["mileage_in_km"].between(*MILEAGE_RANGE), f"Mileage outside {MILEAGE_RANGE}")

out = pd.DataFrame({
    "brand": df["brand"],
    "model": df["model"],
    "color": df["color"].fillna("unknown"),
    "year": df["year_num"].astype(int),
    "age": REFERENCE_YEAR - df["year_num"].astype(int),
    "price_eur": df["price_in_euro_num"],
    "power_ps": df["power_ps_num"],
    "mileage_km": df["mileage_in_km"],
    "fuel_type": df["fuel_type"],
    "transmission_type": df["transmission_type"],
    "consumption_l_100km": first_number(df["fuel_consumption_l_100km"]),
    "co2_g_km": first_number(df["fuel_consumption_g_km"]),
    "offer_description": df["offer_description"],
})

out = apply_rule(out, ~out.duplicated(subset=list(out.columns)), "Exact duplicate rows")
key = ["brand", "model", "year", "price_eur", "mileage_km", "power_ps",
       "fuel_type", "transmission_type", "color"]
out = apply_rule(out, ~out.duplicated(subset=key), "Near-duplicates (same car data, different text)")

os.makedirs("reports", exist_ok=True)
out.to_csv(CLEAN_PATH, index=False)

lines = [f"Rows at start: {start_rows}"]
lines += [f"{name}: {count}" for name, count in log]
lines += [f"Rows at end: {len(out)} ({len(out) / start_rows * 100:.1f}% kept)"]
with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
print()
print("Rows at end:", len(out), f"({len(out) / start_rows * 100:.1f}% kept)")
print(out.drop(columns=["offer_description"]).describe().T)
print("Fuel types:", out["fuel_type"].value_counts().to_dict())
print("Brands:", out["brand"].nunique(), "| Models:", out["model"].nunique())
print("Missing values:")
print(out.isna().sum())
