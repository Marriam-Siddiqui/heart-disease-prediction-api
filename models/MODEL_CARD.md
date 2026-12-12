# Model Card v1.0.0

- **Model version:** 1.0.0
- **Created:** 2026-08-11 13:43:03 UTC
- **Final artifact:** `models/model_v1.joblib`
- **Preprocessor artifact:** `models/preprocessor_v1.joblib`
- **Trained pipeline source:** `models/best_model.pkl`

## Evaluation metrics on held-out test set
- Accuracy: 0.8852
- Precision: 0.8611
- Recall: 0.9394
- F1 Score: 0.8986
- ROC-AUC: 0.9838

## Reload and predict
```python
from pathlib import Path
import joblib
import pandas as pd
from src.feature_engineering import engineer_features

root = Path('.')
preprocessor = joblib.load(root / 'models' / 'preprocessor_v1.joblib')
model = joblib.load(root / 'models' / 'model_v1.joblib')

raw_input = {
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
}

input_df = pd.DataFrame([raw_input])
input_df = engineer_features(input_df)
transformed = preprocessor.transform(input_df)
prediction = model.predict(transformed)[0]
probability = model.predict_proba(transformed)[0][1]
print(prediction, probability)
```

## Model input features
[
  "cp_0",
  "cp_1",
  "cp_2",
  "cp_3",
  "restecg_0",
  "restecg_1",
  "restecg_2",
  "slope_0",
  "slope_1",
  "slope_2",
  "thal_0",
  "thal_1",
  "thal_2",
  "thal_3",
  "age",
  "sex",
  "trestbps",
  "chol",
  "fbs",
  "thalach",
  "exang",
  "oldpeak",
  "ca",
  "chol_age_ratio",
  "thalach_age_diff",
  "bp_pulse_product",
  "oldpeak_risk",
  "age_risk_bin",
  "high_cholesterol_flag",
  "high_bp_flag",
  "max_hr_reserve",
  "risk_factor_count",
  "chest_pain_thal_interaction"
]
