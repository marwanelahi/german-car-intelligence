# German Car Intelligence

Used-car price prediction for the German market.

## What it does
- Cleans a German used-car dataset (242,564 records)
- Compares machine learning models with scikit-learn
- Serves price estimates through a FastAPI backend
- Shows the estimate, price range and warnings in a React web form

## Tools
Python, pandas, NumPy, scikit-learn, FastAPI, React, Vite

## Data and models
The dataset and trained model files are not included in this repository.
The models must be built locally before the app can run.

## Status
In progress. Planned next: screenshots, model card, Docker and automated testing.

## Results
Original Random Forest on test data: R2 0.913, median error 8.9%, mean absolute error EUR 3,186.

| Validation data | Large model | Compact model (used by the app) |
|---|---|---|
| Size | 703 MB | 64 MB |
| R2 | 0.923 | 0.920 |
| Median error | 8.9% | 9.0% |
| Mean absolute error | EUR 3,259 | EUR 3,308 |
