import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

from src.data_load import load_data
from src.feature_engineering import engineer_features
from src.preprocess import (
    CATEGORICAL_FEATURES,
    build_preprocessing_pipeline,
    get_feature_names,
)

RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")


def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, proba),
    }


def save_metrics(records):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(RESULTS_DIR / "model_comparison.csv", index=False)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    print(f"\n📊 Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    X = df.drop(columns=["target"])
    y = df["target"]

    print("\n🔧 Phase 5: Feature Engineering")
    X = engineer_features(X)
    print(f"Engineered dataset shape: {X.shape}")

    print("\n🔄 Phase 4: Train/Test Split")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    preprocessor = build_preprocessing_pipeline()
    preprocessor.fit(X_train)
    X_train_transformed = preprocessor.transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    remainder_features = [
        col
        for col in X.columns
        if col not in CATEGORICAL_FEATURES
    ]
    feature_names = get_feature_names(preprocessor, remainder_features)
    with open(MODELS_DIR / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2)

    models = [
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
        ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("Gradient Boosting", GradientBoostingClassifier(n_estimators=100, random_state=42)),
    ]

    records = []
    for name, model in models:
        metrics = evaluate_model(
            name,
            model,
            X_train_transformed,
            y_train,
            X_test_transformed,
            y_test,
        )
        records.append(metrics)
        joblib.dump(model, MODELS_DIR / f"{name.replace(' ', '_').lower()}.pkl")
        print(f"Saved model: {name}")

    save_metrics(records)
    print(f"\n✅ Saved metrics to {RESULTS_DIR / 'model_comparison.csv'}")
    print(pd.DataFrame(records).round(4))

    with open(MODELS_DIR / "train_record.json", "w", encoding="utf-8") as f:
        json.dump({"feature_names": feature_names}, f, indent=2)


if __name__ == "__main__":
    main()
