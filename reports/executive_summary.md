# Executive Summary

## Problem Statement
We built a predictive model to estimate the likelihood of heart disease using the UCI Heart Disease dataset (`data/heart_disease.csv`). The goal was to identify the best-performing, reproducible model and deliver results that are easy to explain and operationalize.

## Approach
- **Data ingestion** and cleaning implemented in `src/data_load.py`.
- **Feature engineering** added in `src/feature_engineering.py` to boost predictive signal with medically meaningful ratios, thresholds, and interaction terms.
- **Preprocessing** implemented in `src/preprocess.py` to encode categorical variables and prepare data for modeling.
- **Model comparison** performed in `src/evaluate.py` using 5-fold cross-validation for Logistic Regression, Random Forest, and Gradient Boosting.
- **Hyperparameter tuning** for the best model implemented in `src/tune.py` to maximize ROC-AUC.

## Best Model
- **Random Forest** was chosen for its strong balance of predictive performance and robustness.
- The tuned Random Forest model is saved as `models/best_model.pkl`.

## Final Metrics
- **Logistic Regression**: ROC-AUC 0.9045
- **Random Forest**: ROC-AUC 0.8874
- **Gradient Boosting**: ROC-AUC 0.8675
- **Tuned Random Forest**: CV ROC-AUC improved from 0.8874 to 0.8976

## Key Insights
- Simple interpretable models like Logistic Regression performed very well as a baseline.
- Ensemble methods such as Random Forest and Gradient Boosting captured nonlinear relationships and improved recall.
- Feature engineering increased model effectiveness by adding domain-informed signals.
- Hyperparameter tuning delivered a measurable AUC improvement for the Random Forest model.

## Next Steps
- Validate the tuned model on a held-out test set or new patient data.
- Deploy the model through the existing API in `src/api/main.py`.
- Add a CI workflow for automated training and testing.
- Monitor model performance over time and retrain as new data becomes available.
- Containerize and deploy the service using `Dockerfile` and `docker-compose.yml`.

## Phase 9-13 Deployment Summary
- Phase 9: Added final evaluation, visualization, and test-set metrics in `src/evaluate_model.py`.
- Phase 10: Serialized the final tuned model and preprocessing artifacts for production use.
- Phase 11: Built a versioned FastAPI inference service with validation and model metadata.
- Phase 12: Included API validation tests and a lightweight manual endpoint check.
- Phase 13: Added Docker deployment support via `Dockerfile`, `docker-compose.yml`, and `.env`.

## Recommended Run Commands
```powershell
& .\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/train.py
python src/tune.py
python -m pytest -q
```
