import glob

import pandas as pd

files = glob.glob("data/*.csv")
if not files:
    print("No CSV file found in the data folder yet.")
    raise SystemExit(1)

path = files[0]
print("Reading:", path)
try:
    df = pd.read_csv(path)
except UnicodeDecodeError:
    df = pd.read_csv(path, encoding="latin-1")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
print("Rows and columns:", df.shape)
print(df.dtypes)
print(df.head(3).T)
print("Missing values per column:")
print(df.isna().sum())
print(df.describe().T)
