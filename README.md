# German Car Intelligence

[![CI](https://github.com/marwanelahi/german-car-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/marwanelahi/german-car-intelligence/actions/workflows/ci.yml)

A web app that estimates the price of a used car in Germany. It gives a price **range** and says how much the estimate can be trusted, instead of showing one confident number.

It is built from 242,564 real 2023 listings, with a scikit-learn model, a FastAPI backend and a React website. Docker runs the whole app with one command, and GitHub Actions tests every change.

![A 2015 Mercedes-Benz C 180, estimated at 15,770 euros with standard confidence](docs/screenshots/standard-estimate.png)

## What makes it different

- **Ranges that were checked.** On the validation cars, 80% of real prices fall inside the range. On the test cars, it is 79 to 80%, depending on the confidence level.
- **It says when it is unsure.** Rare models, cars aged 15 or more and very high mileage get a wider range and a clear warning.
- **Compared with simple methods.** The model has to beat "the median price of the same model and year", not just a random guess.
- **Small enough to deploy.** The app's model is 64 MB instead of 703 MB, and its average error is only €49 higher.

## Results

Validation data, 36,391 cars that were not used for training:

| Method | Average error (MAE) | Median error | R² |
|---|---|---|---|
| Median price of the same model and year | €4,365 | 12.9% | 0.869 |
| Ridge regression | €4,977 | 14.2% | 0.831 |
| HistGradientBoosting | €3,336 | 9.3% | 0.922 |
| Random Forest, 703 MB | €3,259 | 8.9% | 0.923 |
| **Compact Random Forest, 64 MB (used by the app)** | **€3,308** | **9.0%** | **0.920** |

On the separate test data, the 703 MB Random Forest had an average error of €3,186, a median error of 8.9% and an R² of 0.913.

The [model card](MODEL_CARD.md) explains the data, the weak spots and the limits of this evaluation.

## How it works

```mermaid
flowchart LR
    A[2023 listings] --> B[Clean the data]
    B --> C[Train and compare models]
    C --> D[Compact model]
    C --> E[Price ranges and safety rules]
    D --> F[FastAPI backend]
    E --> F
    F --> G[React website]
```

Older or high-mileage cars get a warning and a wider range:

![A 2005 VW Golf with 220,000 km, estimated at 2,800 euros with a caution label](docs/screenshots/caution-estimate.png)

## Run it with Docker

The dataset and the trained model are not in this repository. To try the app without them, first build a small demo model from **made-up** cars. Its prices are not real.

```bash
git clone https://github.com/marwanelahi/german-car-intelligence.git
cd german-car-intelligence

docker compose build
docker run --rm --user root -v "$PWD:/work" -w /work \
  german-car-intelligence-api python scripts/make_demo_model.py

docker compose up
```

Then open http://localhost:8080. The API documentation is at http://localhost:8000/docs.

If you already have the real model files in `models/`, skip the `docker run` step.

## Build the real model

You need Python 3.14 and the *Germany Used Cars Dataset 2023*, saved as `data/data.csv`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.clean_data          # writes data/clean.csv
python -m src.benchmark_compact   # trains the 64 MB model
python -m src.build_guardrails    # price ranges and safety rules
python -m tests.test_api          # checks the API
```

`python -m src.train_models` repeats the full model comparison. It also saves the 703 MB model.

To work on the code without Docker, run `npm install` in `frontend/` once, then start both parts with `./run_dev.sh` and open http://localhost:5173.

## API

| Request | What it returns |
|---|---|
| `GET /health` | Whether the API is running and the model is loaded |
| `GET /options` | Supported brands, models, fuel types and limits |
| `POST /predict` | Estimate, price range, confidence level and warnings |

## Automatic tests

Every push to `main` and every pull request runs [these checks](.github/workflows/ci.yml):

1. The cleaning, training and range scripts run on made-up cars, and then the API tests run.
2. The website is checked for code problems and built.
3. The Docker images are built and started together, and the website is asked for a price.

These checks show that the software works. They do not measure the accuracy of the real model.

## Project structure

```text
api/          FastAPI backend
frontend/     React website
src/          Data cleaning, training and analysis
scripts/      Demo model for tests
reports/      Saved results
tests/        API tests
```

## Limits

The prices come from 2023 listings, so they do not show today's market. They are asking prices, not final sale prices. The estimates are not valuations or offers.

## Next steps

- Deploy the app to the cloud with a public link
- Describe the cloud setup as code with Terraform
- Add basic monitoring
