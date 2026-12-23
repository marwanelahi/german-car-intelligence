import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
df = pd.read_csv("data/data.csv").drop(columns=["Unnamed: 0"])

print("=== Values that are not plain numbers ===")
for col in ["year", "price_in_euro", "power_kw", "power_ps"]:
    num = pd.to_numeric(df[col], errors="coerce")
    bad = df.loc[num.isna() & df[col].notna(), col]
    print(col, "-> not numeric:", len(bad), "| examples:", bad.value_counts().head(8).to_dict())
    df[col + "_num"] = num

print()
print("=== Numbers after conversion ===")
cols = ["year_num", "price_in_euro_num", "power_ps_num", "mileage_in_km"]
print(df[cols].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).T)

print()
print("=== Categories ===")
print(df["fuel_type"].value_counts())
print(df["transmission_type"].value_counts())
print("Brands:", df["brand"].nunique(), "| Models:", df["model"].nunique())
print(df["brand"].value_counts().head(10))

print()
print("=== Duplicates and checks ===")
dup_cols = [c for c in df.columns if not c.endswith("_num")]
print("Exact duplicate rows:", df.duplicated(subset=dup_cols).sum())
print("Rows with price 0 or below:", (df["price_in_euro_num"] <= 0).sum())
print("Rows with mileage 0:", (df["mileage_in_km"] == 0).sum())
reg_year = pd.to_numeric(df["registration_date"].str[-4:], errors="coerce")
print("Rows where year differs from registration year:", (reg_year.notna() & (reg_year != df["year_num"])).sum())
