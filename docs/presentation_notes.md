Project presentation notes — Phases 1–5

These notes summarize what we implemented and the artifacts to present. They are documentation only — no runnable code here.

Phase 1 — Problem Definition
- Problem: Binary classification — predict whether a patient has heart disease (Yes/No).
- Business objectives: early detection, identify risk factors, reduce late-stage diagnoses.
- Success metrics: target accuracy ~80%; prioritize recall for sick patients (goal ≥85%).
- Assumptions/constraints: medical data accuracy, privacy must be protected, prediction latency target (e.g., <0.1s), explainability required.

Phase 2 — Data Collection
- Dataset: `data/heart_disease.csv` (303 rows, 14 columns).
- Source: UCI / Kaggle style public dataset.
- Data dictionary saved as: `docs/data_dictionary.json` (column types, sample values, unique counts).
- Target variable: `target` (0 = healthy, 1 = disease).

Phase 3 — Data Exploration (EDA)
- Basic statistics and distributions computed.
- Missing values: none reported in this dataset.
- Class distribution: 220 healthy, 83 sick.
- Visualization: correlation heatmap saved to `charts/eda_corr.png`.
- Deliverable: printed EDA summary and the saved chart.

Phase 4 — Data Preprocessing
- Cleaning approach: coerce numeric columns, drop rows with missing values (ensures numeric training set).
- Preprocessed sample saved: `data/preprocessed_heart.csv`.
- Train/test split used for modeling: 80% train, 20% test (example shown in training script `src/train.py`).

Phase 5 — Feature Engineering
- Example engineered features created for demonstration:
  - `chol_trestbps_ratio` = chol / (trestbps + 1)
  - `thalach_minus_age` = thalach - age
  - `age_bucket` one-hot encoded into `age_bucket_41-55`, `age_bucket_56-70`, `age_bucket_71+`
- Metadata saved: `models/engineered_features.json` (new features and simple correlations with target).
- Preview saved: `models/engineered_preview.csv`.

Artifacts to present
- `docs/data_dictionary.json`
- `charts/eda_corr.png`
- `data/preprocessed_heart.csv`
- `models/engineered_features.json`
- `models/engineered_preview.csv`
- Model artifact (trained): `models/heart_model.pkl` and `models/features.json` (used by the API)

How to demonstrate live
1. Start the API (docker-compose up -d) and open: http://127.0.0.1:8000/docs
2. Show EDA artifacts (`charts/eda_corr.png`) and data dictionary (`docs/data_dictionary.json`).
3. Show preprocessing and feature-engineering artifacts (`data/preprocessed_heart.csv`, `models/engineered_features.json`).
4. Run a live prediction via the `/predict` endpoint using the example payload from `README.md`.
5. Explain model evaluation results (see `src/train.py` printed metrics).

Notes
- All presentation materials are documentation-only; no teaching logic is embedded in scripts.
- If you want slide-ready text, I can generate per-phase markdown files under `docs/presentation/`.
