# Heart Disease Prediction API

A FastAPI service that estimates heart-disease risk from 13 clinical features using a trained scikit-learn model.

> **Medical disclaimer:** This project is for educational and research use only. It is not a medical device and must not be used to diagnose, treat, or make decisions about a person's health.

## Features

- Validated patient input and prediction endpoints built with FastAPI and Pydantic.
- Reusable feature engineering and preprocessing for model inference.
- Health and model-metadata endpoints.
- Training, model comparison, hyperparameter tuning, and evaluation scripts.
- Docker and Docker Compose support.
- Pytest coverage for API and data behavior.

## Technology stack

- Python 3.11
- FastAPI, Uvicorn, and Pydantic
- pandas, NumPy, scikit-learn, and joblib
- Docker / Docker Compose
- pytest

## Architecture

For predictions, input is validated by the API, transformed by the shared feature-engineering and preprocessing pipeline, and passed to the saved classifier. Training scripts load the dataset, evaluate candidate models, and write local model and report artifacts.

```text
Client
  └── FastAPI (src/api/main.py)
       ├── Pydantic input validation
       ├── Feature engineering (src/feature_engineering.py)
       ├── Saved preprocessor (models/preprocessor_v1.joblib)
       └── Saved classifier (models/model_v1.joblib)

Training: src/data_load.py → src/preprocess.py / src/feature_engineering.py
          → src/train.py / src/tune.py → local models and results
```

## Getting started

### Prerequisites

- Python 3.11 or later (the pinned dependencies are tested with Python 3.11).
- Docker Engine and the Docker Compose plugin, if using containers.

### Local installation

Clone the repository, create a virtual environment, and install dependencies:

```powershell
git clone https://github.com/Marriam-Siddiqui/heart-disease-prediction-api.git
cd heart-disease-prediction-api
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, create and activate the environment with:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start the API:

```bash
python run.py
```

The service listens at `http://localhost:8000`. Interactive API documentation is available at `http://localhost:8000/docs`.

### Docker

Create the local environment file, then build and start the API:

```powershell
Copy-Item .env.example .env
docker compose up --build -d
docker compose logs -f api
```

Stop the service with `docker compose down`. The container includes the small inference artifacts required by the API; it does not include the dataset or training-only artifacts.

## Environment variables

Copy `.env.example` to `.env`. The example contains non-secret defaults; do not commit your local `.env`.

| Variable | Default | Description |
| --- | --- | --- |
| `API_PORT` | `8000` | Port used by the API server and exposed by Docker Compose. |
| `MODEL_FILE` | `models/model_v1.joblib` | Path to the serialized classifier, relative to the project root. |
| `PREPROCESSOR_FILE` | `models/preprocessor_v1.joblib` | Path to the serialized preprocessor. |
| `FEATURES_FILE` | `models/feature_names.json` | Path to the model feature-name metadata. |
| `MODEL_VERSION` | `1.0.0` | Version returned in API metadata. |

Docker Compose reads these values from `.env`. For a local `python run.py` launch, set any overrides in your shell; otherwise the application uses the defaults shown above.

## Usage

Available endpoints:

- `GET /health` — service status and model version.
- `GET /model-info` — model type and input/model feature names.
- `POST /predict` — prediction for a patient record.

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233,
    "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
    "oldpeak": 2.3, "slope": 2, "ca": 0, "thal": 2
  }'
```

The response contains a `disease_prediction` label, estimated `probability`, and `confidence`. Predictions are experimental and are not clinical guidance.

### Tests and model training

Run the test suite:

```bash
python -m pytest -q
```

The training scripts download the Cleveland heart-disease dataset on first use and save generated data, models, and results locally. Those files are intentionally excluded from Git. The full pipeline runs model comparison and hyperparameter tuning; evaluation can then be run separately:

```bash
python src/train.py
python src/evaluate_model.py
```

For hyperparameter tuning without running the full model-comparison pipeline, use `python src/tune.py`.

The dataset is retrieved by `src/data_load.py` from a public GitHub mirror of the Cleveland heart-disease dataset. Review the source dataset's terms before using or redistributing it.

## Repository layout

```text
src/api/       FastAPI application
src/           Data loading, feature engineering, training, and evaluation
models/        Versioned inference artifacts and model card
tests/         Automated tests
docs/          Project and dataset documentation
reports/       Analysis summaries
results/       Evaluation outputs
charts/        Analysis visualizations
```

## Future improvements

- Add model/data versioning and reproducible training metadata.
- Validate performance on larger, diverse, independently sourced datasets.
- Add monitoring, structured logging, and API authentication for a production deployment.
- Establish clinical and regulatory review before any real-world medical use.

## License

The project code is licensed under the MIT License; see [LICENSE](LICENSE). Third-party datasets and other external assets may have separate terms.
