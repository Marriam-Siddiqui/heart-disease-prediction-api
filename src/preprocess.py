from pathlib import Path
from typing import List

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["cp", "restecg", "slope", "thal"]
BINARY_FEATURES = ["sex", "fbs", "exang", "ca"]


def build_preprocessing_pipeline() -> Pipeline:
    """Create a reusable preprocessing pipeline for categorical and remaining features."""
    categorical_transformer = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ], remainder="passthrough"
    )

    return Pipeline(steps=[("preprocessor", preprocessor)])


def get_feature_names(preprocessor: Pipeline, remainder_features: List[str]) -> List[str]:
    """Return feature names after preprocessing."""
    column_transformer = preprocessor.named_steps["preprocessor"]
    cat_features = column_transformer.named_transformers_["cat"].named_steps[
        "onehot"
    ].get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    return cat_features + remainder_features
