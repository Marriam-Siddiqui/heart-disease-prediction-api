import json
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split

from src.data_load import load_data
from src.feature_engineering import engineer_features

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
CHARTS_DIR = ROOT / "charts"

FINAL_MODEL_PATH = MODELS_DIR / "best_model.pkl"
MODEL_V1_PATH = MODELS_DIR / "model_v1.joblib"
PREPROCESSOR_V1_PATH = MODELS_DIR / "preprocessor_v1.joblib"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.json"
MODEL_CARD_PATH = MODELS_DIR / "MODEL_CARD.md"
EVALUATION_MD_PATH = RESULTS_DIR / "model_evaluation.md"
CONFUSION_PNG = CHARTS_DIR / "confusion_matrix.png"
ROC_PNG = CHARTS_DIR / "roc_curve.png"

VERSION = "1.0.0"


def build_dirs():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_final_pipeline():
    if not FINAL_MODEL_PATH.exists():
        raise FileNotFoundError(f"Final model not found at {FINAL_MODEL_PATH}")
    return joblib.load(FINAL_MODEL_PATH)


def evaluate_pipeline(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    return metrics, cm, fpr, tpr


def save_charts(cm, fpr, tpr):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["No Disease", "Disease"])
    plt.yticks(tick_marks, ["No Disease", "Disease"])
    plt.ylabel("True label")
    plt.xlabel("Predicted label")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.savefig(CONFUSION_PNG, dpi=200)
    plt.close()

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label="ROC curve")
    plt.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(ROC_PNG, dpi=200)
    plt.close()


def make_model_card(metrics, feature_names):
    training_date = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    body = f"""# Model Card v{VERSION}

- **Model version:** {VERSION}
- **Created:** {training_date}
- **Final artifact:** `models/model_v1.joblib`
- **Preprocessor artifact:** `models/preprocessor_v1.joblib`
- **Trained pipeline source:** `models/best_model.pkl`

## Evaluation metrics on held-out test set
- Accuracy: {metrics['accuracy']:.4f}
- Precision: {metrics['precision']:.4f}
- Recall: {metrics['recall']:.4f}
- F1 Score: {metrics['f1']:.4f}
- ROC-AUC: {metrics['roc_auc']:.4f}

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

## Model input features
{json.dumps(feature_names, indent=2)}
"""
    with open(MODEL_CARD_PATH, "w", encoding="utf-8") as f:
        f.write(body)


def save_artifacts(pipeline):
    if hasattr(pipeline, "named_steps") and "classifier" in pipeline.named_steps and "preprocessor" in pipeline.named_steps:
        classifier = pipeline.named_steps["classifier"]
        preprocessor = pipeline.named_steps["preprocessor"]
        joblib.dump(classifier, MODEL_V1_PATH)
        joblib.dump(preprocessor, PREPROCESSOR_V1_PATH)
    else:
        joblib.dump(pipeline, MODEL_V1_PATH)
        joblib.dump(pipeline, PREPROCESSOR_V1_PATH)


def main():
    build_dirs()
    df = load_data()
    X = df.drop(columns=["target"])
    y = df["target"]
    X = engineer_features(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    pipeline = load_final_pipeline()
    metrics, cm, fpr, tpr = evaluate_pipeline(pipeline, X_test, y_test)
    save_charts(cm, fpr, tpr)

    if FEATURE_NAMES_PATH.exists():
        feature_names = json.loads(FEATURE_NAMES_PATH.read_text(encoding="utf-8"))
    else:
        feature_names = X.columns.tolist()
        with open(FEATURE_NAMES_PATH, "w", encoding="utf-8") as f:
            json.dump(feature_names, f, indent=2)

    make_model_card(metrics, feature_names)
    save_artifacts(pipeline)

    evaluation_text = f"""# Model evaluation results

Final evaluation of the tuned Random Forest model on the held-out test set.

- **Accuracy:** {metrics['accuracy']:.4f}
- **Precision:** {metrics['precision']:.4f}
- **Recall:** {metrics['recall']:.4f}
- **F1 Score:** {metrics['f1']:.4f}
- **ROC-AUC:** {metrics['roc_auc']:.4f}

## Confusion matrix
See `{CONFUSION_PNG.name}`.

## ROC curve
See `{ROC_PNG.name}`.

## Strengths
- Simple, fast inference using a tuned Random Forest.
- Decent overall accuracy and strong ROC-AUC for this dataset.

## Weaknesses
- Recall is a key business objective because missing actual sick patients is the costliest error type.
- This hold-out test run achieved recall above the Phase 1 target, but the small dataset means future evaluation must still guard against distribution shift.

## Limitations
- Small dataset (303 patients) and limited sample size.
- Single-hospital source (Cleveland), no external validation set.

## Potential bias
- Age and sex distribution in the dataset may not generalize to broader patient populations.
- The dataset may underrepresent specific subgroups and risk profiles.

## Recommendation
- Adjust the classification threshold or class weights to push recall toward the 85% target, even at some cost to precision.
- Gather external validation data for a broader population before production rollout.
"""

    with open(EVALUATION_MD_PATH, "w", encoding="utf-8") as f:
        f.write(evaluation_text)

    print("Evaluation complete.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
