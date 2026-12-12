import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline

from src.data_load import load_data
from src.feature_engineering import engineer_features
from src.preprocess import build_preprocessing_pipeline, get_feature_names, CATEGORICAL_FEATURES

RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")


def _classifier_params(best_params):
    return {
        key.replace("classifier__", ""): value
        for key, value in best_params.items()
        if key.startswith("classifier__")
    }


def _write_model_card(version, training_date, metrics, params, feature_names):
    body = f"""# Model Card v{version}

- **Model version:** {version}
- **Training date:** {training_date}
- **Model type:** RandomForestClassifier
- **Hyperparameters:**
```
{json.dumps(params, indent=2)}
```
- **Cross-validated ROC-AUC:** {metrics['cv_roc_auc']:.4f}

## Artifact files
- `models/model_v1.joblib`
- `models/preprocessor_v1.joblib`
- `models/best_model.pkl`
- `models/feature_names.json`

## Reload and predict
```python
from pathlib import Path
import joblib
import pandas as pd
from src.feature_engineering import engineer_features

root = Path('.')
preprocessor = joblib.load(root / 'models' / 'preprocessor_v1.joblib')
model = joblib.load(root / 'models' / 'model_v1.joblib')

raw_input = {{
    'age': 63,
    'sex': 1,
    'cp': 3,
    'trestbps': 145,
    'chol': 233,
    'fbs': 1,
    'restecg': 2,
    'thalach': 150,
    'exang': 0,
    'oldpeak': 2.3,
    'slope': 3,
    'ca': 0,
    'thal': 2,
}}

input_df = pd.DataFrame([raw_input])
input_df = engineer_features(input_df)
transformed = preprocessor.transform(input_df)
prediction = model.predict(transformed)[0]
probability = model.predict_proba(transformed)[0][1]
print(prediction, probability)
```

## Features used by the model
{json.dumps(feature_names, indent=2)}
"""

    with open(MODELS_DIR / "MODEL_CARD.md", "w", encoding="utf-8") as f:
        f.write(body)


def run_tuning():
    df = load_data()
    X = df.drop(columns=["target"])
    y = df["target"]

    X = engineer_features(X)

    preprocessor = build_preprocessing_pipeline()
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(random_state=42)),
    ])

    baseline_scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=5,
        scoring="roc_auc",
        n_jobs=-1,
    )
    baseline_auc = baseline_scores.mean()

    param_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [5, 10, None],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf": [1, 2],
    }

    grid = GridSearchCV(
        pipeline,
        param_grid,
        scoring="roc_auc",
        cv=5,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X, y)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tuning_results = pd.DataFrame([
        {"stage": "baseline", "cv_roc_auc": baseline_auc},
        {"stage": "tuned", "cv_roc_auc": grid.best_score_},
    ])
    tuning_results.to_csv(RESULTS_DIR / "tuning_results.csv", index=False)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_pipeline = grid.best_estimator_
    joblib.dump(best_pipeline, MODELS_DIR / "best_model.pkl")

    best_classifier = best_pipeline.named_steps["classifier"]
    best_preprocessor = best_pipeline.named_steps["preprocessor"]
    joblib.dump(best_classifier, MODELS_DIR / "model_v1.joblib")
    joblib.dump(best_preprocessor, MODELS_DIR / "preprocessor_v1.joblib")

    with open(MODELS_DIR / "best_rf_params.json", "w", encoding="utf-8") as f:
        json.dump(grid.best_params_, f, indent=2)

    preprocessor = build_preprocessing_pipeline()
    preprocessor.fit(X)
    remainder_features = [col for col in X.columns if col not in CATEGORICAL_FEATURES]
    feature_names = get_feature_names(preprocessor, remainder_features)
    with open(MODELS_DIR / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2)

    model_card_metrics = {"cv_roc_auc": grid.best_score_}
    training_date = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    classifier_params = _classifier_params(grid.best_params_)
    _write_model_card("1.0.0", training_date, model_card_metrics, classifier_params, feature_names)

    return grid


def main():
    grid = run_tuning()
    print("Best parameters:", grid.best_params_)
    print("Best CV AUC:", round(grid.best_score_, 4))


if __name__ == "__main__":
    main()
