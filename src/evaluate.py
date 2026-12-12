import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def cross_validate_models(X, y, preprocessor, cv=5):
    """Run 5-fold cross-validation and return averaged model metrics."""
    models = [
        ("Logistic Regression", LogisticRegression(max_iter=5000, random_state=42, solver="liblinear")),
        ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("Gradient Boosting", GradientBoostingClassifier(n_estimators=100, random_state=42)),
    ]

    records = []
    trained_pipelines = {}
    for name, model in models:
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", model),
        ])

        results = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=SCORING,
            return_train_score=False,
            n_jobs=-1,
        )

        record = {
            "model": name,
            "accuracy": results["test_accuracy"].mean(),
            "precision": results["test_precision"].mean(),
            "recall": results["test_recall"].mean(),
            "f1": results["test_f1"].mean(),
            "roc_auc": results["test_roc_auc"].mean(),
        }
        records.append(record)

        pipeline.fit(X, y)
        trained_pipelines[name] = pipeline

    return pd.DataFrame(records), trained_pipelines


def save_model_comparison(df: pd.DataFrame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(path, index=False)


def plot_model_comparison(df: pd.DataFrame, path):
    metrics = df.set_index("model")[['accuracy', 'precision', 'recall', 'f1', 'roc_auc']]
    ax = metrics.plot(kind="bar", figsize=(10, 6), rot=0)
    ax.set_title("Model comparison: cross-validated performance")
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.legend(title="Metric")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=200)
    plt.close()
