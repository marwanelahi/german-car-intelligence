import difflib
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.features import build_features

logger = logging.getLogger("german_car_api")

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "compact_experimental.joblib"
GUARDRAILS_PATH = ROOT / "models" / "guardrails.json"
MODEL_NAME = "compact_experimental"

RANGE_NOTE = (
    "About 80% of comparable cars in our validation data fell inside this range. "
    "Roughly 1 in 5 will fall outside it. This is an estimate, not a guaranteed price."
)

CONFIDENCE_TEXT = {
    "standard": "The model has seen this brand and model many times, and the car is not unusually old or high-mileage.",
    "caution": "The model has less data for this car (rarer model, older car, or high mileage), so the range is wider.",
    "low_confidence": "The model has seen this brand and model very rarely or never, so the estimate is very uncertain.",
}


def norm(text):
    return " ".join(str(text).casefold().split())


def norm_brand(text):
    return norm(text).replace(" ", "-")


def round_price(value):
    return int(round(float(value) / 10.0) * 10)


def confidence_tier(seen, age, mileage, thresholds):
    if seen < thresholds["low_confidence_below_count"]:
        return "low_confidence"
    if (
        seen < thresholds["caution_below_count"]
        or age >= thresholds["old_car_age_years"]
        or mileage >= thresholds["high_mileage_km"]
    ):
        return "caution"
    return "standard"


class CarInput(BaseModel):
    brand: str = Field(min_length=1, max_length=60, examples=["volkswagen"])
    model: str = Field(min_length=1, max_length=100, examples=["Volkswagen Golf"])
    year: int = Field(description="Registration year", examples=[2018])
    mileage_km: float = Field(ge=0, examples=[60000])
    power_ps: float = Field(gt=0, examples=[115])
    fuel_type: str = Field(min_length=1, max_length=40, examples=["Petrol"])
    transmission_type: str = Field(min_length=1, max_length=40, examples=["Manual"])
    consumption_l_100km: float | None = Field(default=None, ge=0)
    co2_g_km: float | None = Field(default=None, ge=0)


class PredictionOut(BaseModel):
    estimate_eur: int
    range_low_eur: int
    range_high_eur: int
    range_note: str
    confidence: str
    confidence_explanation: str
    warnings: list[str]
    brand_used: str
    model_used: str
    age_years: int
    brand_model_training_count: int
    dataset_note: str
    model_name: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading guardrails and model...")
    with open(GUARDRAILS_PATH, encoding="utf-8") as f:
        guardrails = json.load(f)

    model = joblib.load(MODEL_PATH)
    try:
        model.steps[-1][1].n_jobs = 1  # one car at a time: a single thread is faster
    except Exception:
        logger.warning("Could not set n_jobs=1 on the final estimator.")

    built_with = guardrails.get("built_with", {}).get("scikit_learn")
    version_match = built_with == sklearn.__version__
    if not version_match:
        logger.warning("scikit-learn %s now, guardrails built with %s", sklearn.__version__, built_with)

    known = guardrails["known_models"]
    app.state.guardrails = guardrails
    app.state.model = model
    app.state.version_match = version_match
    app.state.lookups = {
        "brand": {norm_brand(b): b for b in known},
        "models": {b: {norm(m): m for m in ms} for b, ms in known.items()},
        "fuel": {norm(f): f for f in guardrails["fuel_types"]},
        "transmission": {norm(t): t for t in guardrails["transmission_types"]},
    }
    app.state.options = {
        "brands": sorted(known),
        "models_by_brand": {
            b: [m for m, _ in sorted(ms.items(), key=lambda kv: (-kv[1], kv[0]))]
            for b, ms in sorted(known.items())
        },
        "fuel_types": guardrails["fuel_types"],
        "transmission_types": guardrails["transmission_types"],
        "year_range": guardrails["year_range"],
        "mileage_max_km": guardrails["mileage_max_km"],
        "power_ps_range": guardrails["power_ps_range"],
        "dataset_note": guardrails["dataset_note"],
    }
    logger.info("Ready.")
    yield


app = FastAPI(
    title="German Car Intelligence API",
    description="Used-car price estimates based on the 2023 Germany Used Cars dataset.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173", "http://127.0.0.1:5173",
        "http://localhost:3000", "http://127.0.0.1:3000",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        "model_loaded": hasattr(request.app.state, "model"),
        "model_name": MODEL_NAME,
        "scikit_learn": sklearn.__version__,
        "scikit_learn_matches_guardrails": request.app.state.version_match,
    }


@app.get("/options")
def options(request: Request):
    return request.app.state.options


@app.post("/predict", response_model=PredictionOut)
def predict(car: CarInput, request: Request):
    state = request.app.state
    g = state.guardrails
    lk = state.lookups
    warnings = []

    year_min, year_max = g["year_range"]
    if not (year_min <= car.year <= year_max):
        raise HTTPException(422, f"year must be between {year_min} and {year_max}. The dataset covers these registration years.")
    if car.mileage_km > g["mileage_max_km"]:
        raise HTTPException(422, f"mileage_km must be at most {g['mileage_max_km']}.")
    ps_min, ps_max = g["power_ps_range"]
    if not (ps_min <= car.power_ps <= ps_max):
        raise HTTPException(422, f"power_ps must be between {ps_min:.0f} and {ps_max:.0f}.")

    fuel = lk["fuel"].get(norm(car.fuel_type))
    if fuel is None:
        raise HTTPException(422, f"fuel_type must be one of: {g['fuel_types']}")
    transmission = lk["transmission"].get(norm(car.transmission_type))
    if transmission is None:
        raise HTTPException(422, f"transmission_type must be one of: {g['transmission_types']}")

    brand = lk["brand"].get(norm_brand(car.brand))
    if brand is None:
        close = difflib.get_close_matches(norm_brand(car.brand), list(lk["brand"]), n=3)
        hint = f" Did you mean: {[lk['brand'][c] for c in close]}?" if close else ""
        raise HTTPException(422, f"Unknown brand '{car.brand}'. Use GET /options for the supported brands.{hint}")

    model_name = lk["models"][brand].get(norm(car.model))
    if model_name is None:
        model_name = car.model.strip()
        seen = 0
        close = difflib.get_close_matches(norm(car.model), list(lk["models"][brand]), n=3)
        hint = f" Did you mean: {[lk['models'][brand][c] for c in close]}?" if close else ""
        warnings.append(
            f"The model '{model_name}' never appeared in the training data for {brand}. "
            f"The estimate is very uncertain.{hint}"
        )
    else:
        seen = g["known_models"][brand][model_name]
        if seen < g["thresholds"]["caution_below_count"]:
            warnings.append(
                f"This brand and model appear only {seen} time(s) in the training data, so accuracy is lower."
            )

    age = g["reference_year"] - car.year
    thr = g["thresholds"]
    if age >= thr["old_car_age_years"]:
        warnings.append(
            f"Cars aged {thr['old_car_age_years']}+ years (including classic and collector cars) are estimated less accurately."
        )
    if car.mileage_km >= thr["high_mileage_km"]:
        warnings.append(f"Mileage of {thr['high_mileage_km']:,} km or more is estimated less accurately.")

    consumption = car.consumption_l_100km
    if consumption is not None and consumption > g["consumption_max_valid"]:
        warnings.append("consumption_l_100km was too high to be valid and was ignored.")
        consumption = None
    co2 = car.co2_g_km
    if co2 is not None and co2 > g["co2_max_valid"]:
        warnings.append("co2_g_km was too high to be valid and was ignored.")
        co2 = None

    row = pd.DataFrame([{
        "brand": brand,
        "model": model_name,
        "fuel_type": fuel,
        "transmission_type": transmission,
        "age": float(age),
        "power_ps": float(car.power_ps),
        "mileage_km": float(car.mileage_km),
        "consumption_l_100km": np.nan if consumption is None else float(consumption),
        "co2_g_km": np.nan if co2 is None else float(co2),
    }])

    pred_log = float(state.model.predict(build_features(row))[0])
    estimate = float(np.exp(pred_log))

    tier = confidence_tier(seen, age, car.mileage_km, thr)
    q = g["interval"]["log_residual_quantiles"][tier]
    low = estimate * float(np.exp(q["lower"]))
    high = estimate * float(np.exp(q["upper"]))

    return PredictionOut(
        estimate_eur=round_price(estimate),
        range_low_eur=round_price(low),
        range_high_eur=round_price(high),
        range_note=RANGE_NOTE,
        confidence=tier,
        confidence_explanation=CONFIDENCE_TEXT[tier],
        warnings=warnings,
        brand_used=brand,
        model_used=model_name,
        age_years=age,
        brand_model_training_count=int(seen),
        dataset_note=g["dataset_note"],
        model_name=MODEL_NAME,
    )
