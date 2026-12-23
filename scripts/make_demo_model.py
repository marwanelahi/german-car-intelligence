"""Build a small demo model from made-up cars.

The real dataset and model are not in this repository, so automated tests (and
anyone who only wants to try the app) can use this instead. It writes fake
listings in the format of the raw dataset, then runs the project's own scripts
on them: cleaning, training and guardrails.

Prices from the demo model are NOT real. Existing model files are never replaced.

Run from the project folder:  python scripts/make_demo_model.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = ["compact_experimental.joblib", "guardrails.json"]
STEPS = ["src.clean_data", "src.benchmark_compact", "src.build_guardrails"]

BRANDS = {
    "volkswagen": ("Volkswagen", ["Golf", "Polo"], 1.0),
    "audi": ("Audi", ["A3", "A4"], 1.3),
    "bmw": ("BMW", ["118", "320"], 1.35),
    "mercedes-benz": ("Mercedes-Benz", ["A 180", "C 180"], 1.4),
    "opel": ("Opel", ["Astra", "Corsa"], 0.8),
    "ford": ("Ford", ["Focus", "Fiesta"], 0.8),
    "skoda": ("Skoda", ["Octavia", "Fabia"], 0.9),
    "seat": ("SEAT", ["Leon", "Ibiza"], 0.9),
    "renault": ("Renault", ["Clio", "Megane"], 0.75),
    "toyota": ("Toyota", ["Yaris", "Corolla"], 0.95),
    "hyundai": ("Hyundai", ["i20", "i30"], 0.85),
    "peugeot": ("Peugeot", ["208", "308"], 0.8),
}


def fake_listings(rows=6000, seed=42):
    rng = np.random.default_rng(seed)
    cars = [(b, f"{name} {m}", f) for b, (name, models, f) in BRANDS.items() for m in models]
    weights = np.array([4.0 if model == "Volkswagen Golf" else 1.0 for _, model, _ in cars])
    chosen = [cars[i] for i in rng.choice(len(cars), size=rows, p=weights / weights.sum())]

    year = rng.integers(1996, 2024, rows)
    age = 2023 - year
    power_ps = rng.integers(60, 300, rows)
    mileage = np.clip(rng.normal(14_000, 4_000, rows) * (age + 0.5), 10, 400_000).round()
    factor = np.array([f for _, _, f in chosen])
    price = 15_000 * factor * (power_ps / 110) ** 0.8 * np.exp(-0.09 * age - mileage / 500_000)
    price = np.clip(price * np.exp(rng.normal(0, 0.12, rows)), 600, 400_000).round()

    # A few very rare models, so the "low confidence" level has cars in it too.
    models = [m for _, m, _ in chosen]
    for i in rng.choice(rows, size=rows // 25, replace=False):
        models[i] = f"{models[i]} Special {rng.integers(1, 5)}"

    return pd.DataFrame({
        "brand": [b for b, _, _ in chosen],
        "model": models,
        "color": rng.choice(["black", "white", "grey"], rows),
        "registration_date": [f"01/{y}" for y in year],
        "year": year,
        "price_in_euro": price,
        "power_kw": (power_ps / 1.35962).round(),
        "power_ps": power_ps,
        "transmission_type": rng.choice(["Manual", "Automatic"], rows),
        "fuel_type": rng.choice(["Petrol", "Diesel"], rows),
        "fuel_consumption_l_100km": [f"{v:.1f} l/100 km".replace(".", ",") for v in rng.uniform(4, 10, rows)],
        "fuel_consumption_g_km": [f"{v} g/km" for v in rng.integers(90, 220, rows)],
        "mileage_in_km": mileage,
        "offer_description": "Made-up demo listing",
    })


def main():
    models_dir = ROOT / "models"
    existing = [name for name in MODEL_FILES if (models_dir / name).exists()]
    if existing:
        sys.exit(f"Stopped: models/ already contains {', '.join(existing)}. Nothing was changed.")

    # Work in a temporary folder, so data/ and reports/ in the project stay untouched.
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "data").mkdir()
        fake_listings().to_csv(Path(tmp) / "data" / "data.csv")
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        for step in STEPS:
            print(f"\n##### {step}", flush=True)
            subprocess.run([sys.executable, "-m", step], cwd=tmp, env=env, check=True)
        models_dir.mkdir(exist_ok=True)
        for name in MODEL_FILES:
            shutil.copy(Path(tmp) / "models" / name, models_dir / name)

    print("\nDemo model saved in models/. Its prices are made up.")


if __name__ == "__main__":
    main()
