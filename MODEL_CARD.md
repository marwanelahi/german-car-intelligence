# Model card: German Car Intelligence

## Summary

| | |
|---|---|
| **Task** | Estimate the asking price of a used car in Germany, with a price range |
| **Model** | Random Forest (scikit-learn), 80 trees, at least 5 cars per leaf, 64 MB |
| **Predicts** | The logarithm of the price, converted back to euros |
| **Data** | Germany Used Cars Dataset 2023 |
| **Made for** | Learning and demonstration |

**Do not use it** for financial decisions, insurance, or as an official valuation.

## Data

The raw data has 251,079 listings. After cleaning, 242,564 remain (96.6%).

| Removed because of | Rows |
|---|---|
| Exact duplicates | 6,540 |
| Near-duplicates (same car, different text) | 1,174 |
| Price outside €500 to €500,000 | 228 |
| Broken values in year, price or power | 199 |
| Mileage above 500,000 km | 131 |
| Missing engine power | 128 |
| Missing mileage | 60 |
| Power outside 30 to 1,000 PS | 55 |

The cleaned data covers cars registered from 1995 to 2023. It was split at random:

| Part | Cars | Share |
|---|---|---|
| Training | 169,788 | 70% |
| Validation | 36,391 | 15% |
| Test | 36,385 | 15% |

**Inputs:** brand, model, fuel type, transmission, age, power and mileage. Fuel consumption and CO₂ are optional. Colour and the seller's text are not used.

## Accuracy

Compact model, on the validation cars:

| Measure | Result |
|---|---|
| Average error (MAE) | €3,308 |
| Median error | 9.0% |
| Estimates within 10% of the real price | 54.0% |
| Estimates within 20% of the real price | 79.2% |
| R² | 0.920 |

## Price ranges

The range is meant to contain the real price for 80% of cars. It was set on the validation cars, so its coverage there is about 80% by design. The test cars are the more useful check.

| Confidence level | When it applies | Range around the estimate | Real price inside range (test) |
|---|---|---|---|
| Standard | All other cars | -16% to +20% | 80.2% of 30,168 cars |
| Caution | Model seen fewer than 20 times, car aged 15 or more, or 200,000 km or more | -35% to +48% | 78.9% of 6,050 cars |
| Low confidence | Model seen fewer than 5 times | -42% to +90% | 80.2% of 167 cars |

## Where it is weak

Median error on the validation cars, by group:

| Group | Cars | Median error |
|---|---|---|
| All cars | 36,391 | 9.0% |
| 0 to 2 years old | 7,870 | 6.7% |
| 15 to 24 years old | 3,811 | 21.2% |
| 25 years or older | 159 | 33.5% |
| 200,000 km or more | 3,146 | 18.3% |
| Real price below €5,000 | 2,932 | 22.4% |
| Model seen 1 to 4 times in training | 118 | 20.2% |
| Model never seen in training | 29 | 49.6% |

- **Expensive cars are estimated too low.** For cars above €60,000, the estimate is €10,943 below the real price on average.
- **Cheap cars are estimated too high.** For cars below €5,000, it is €624 above on average.

## Limits of this evaluation

- **The test data was looked at more than once** during development. It is a useful check, but not a perfectly untouched final exam.
- **Most tested cars are familiar.** Only 23 test cars had a brand and model that never appeared in training, so accuracy on new models is mostly unknown.
- **The accuracy of the compact model was measured on validation data only.** The test results in the README belong to the larger 703 MB model.
- **The simple comparison methods were scored before a small fix.** They grouped cars by model name without the brand. The code now uses both, but the saved results are from before that change.
- **Prices are from 2023** and are asking prices. The model does not know about price changes since then.
- **Important details are missing.** The model does not know a car's condition, accident history, equipment or location.

## Files

The numbers come from the files in [`reports/`](reports). The range coverage is printed by `python -m src.build_guardrails`.
