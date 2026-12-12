import pandas as pd


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and preprocess heart disease dataset.

    - Copies input DataFrame
    - Coerces columns to numeric where possible
    - Drops rows with any missing values (ensures training-ready data)
    """
    df = df.copy()

    # Coerce numbers encoded as strings to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop rows with any NaNs to produce a clean numeric dataset
    df = df.dropna()

    return df


def get_feature_names():
    return ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']