import pytest
import pandas as pd
from src.utils import clean_data


def test_clean_data_coerces_and_keeps_numeric_rows():
    # strings that represent numbers should be coerced to numeric
    df = pd.DataFrame({
        'age': ['63'], 'sex': ['1'], 'cp': ['3'], 'trestbps': ['145'],
        'chol': ['233'], 'fbs': ['1'], 'restecg': ['2'], 'thalach': ['150'],
        'exang': ['0'], 'oldpeak': ['2.3'], 'slope': ['3'], 'ca': ['0'], 'thal': ['2'],
        'target': ['1']
    })
    result = clean_data(df)
    assert result.shape[0] == 1
    assert result.dtypes['age'] in (int, 'int64', 'float64')


def test_clean_data_drops_rows_with_missing_values():
    df = pd.DataFrame({
        'age': [63, None], 'sex': [1, 0], 'cp': [3, 2], 'trestbps': [145, 130],
        'chol': [233, 250], 'fbs': [1, 0], 'restecg': [2, 0], 'thalach': [150, 140],
        'exang': [0, 1], 'oldpeak': [2.3, 1.4], 'slope': [3, 2], 'ca': [0, 1], 'thal': [2, 3],
        'target': [1, 0]
    })
    result = clean_data(df)
    # one row should be dropped because of missing age
    assert result.shape[0] == 1