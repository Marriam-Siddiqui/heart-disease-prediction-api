import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json
import joblib
from src.data_load import load_data
from src.feature_engineering import engineer_features
from src.preprocess import build_preprocessing_pipeline, get_feature_names, CATEGORICAL_FEATURES
from src.evaluate import cross_validate_models, save_model_comparison, plot_model_comparison
from src.tune import run_tuning

RESULTS_DIR = Path('results')
MODELS_DIR = Path('models')
CHARTS_DIR = Path('charts')


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    X = df.drop(columns=['target'])
    y = df['target']

    print('\nPhase 5: Feature Engineering')
    X = engineer_features(X)
    print(f'Engineered dataset shape: {X.shape}')

    print('\nPhase 6: Model Selection')
    preprocessor = build_preprocessing_pipeline()
    cv_results, trained_pipelines = cross_validate_models(X, y, preprocessor, cv=5)
    save_model_comparison(cv_results, RESULTS_DIR / 'model_comparison.csv')
    plot_model_comparison(cv_results, CHARTS_DIR / 'model_comparison.png')
    print(cv_results.round(4))

    for name, pipeline in trained_pipelines.items():
        joblib.dump(pipeline, MODELS_DIR / f"{name.replace(' ', '_').lower()}.pkl")
        print(f'Saved model: {name}')

    preprocessor.fit(X)
    remainder_features = [col for col in X.columns if col not in CATEGORICAL_FEATURES]
    feature_names = get_feature_names(preprocessor, remainder_features)
    with open(MODELS_DIR / 'feature_names.json', 'w', encoding='utf-8') as f:
        json.dump(feature_names, f, indent=2)

    print('\nPhase 8: Hyperparameter Tuning')
    grid = run_tuning()
    print(f'Best tuned AUC: {grid.best_score_:.4f}')
    print(f"Saved tuned model to {MODELS_DIR / 'best_model.pkl'}")

    print('\nPipeline complete through Phase 8.')


if __name__ == '__main__':
    main()
