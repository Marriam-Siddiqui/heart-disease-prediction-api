import pandas as pd

RAW_FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

ENGINEERED_FEATURES = [
    "chol_age_ratio",
    "thalach_age_diff",
    "bp_pulse_product",
    "oldpeak_risk",
    "age_risk_bin",
    "high_cholesterol_flag",
    "high_bp_flag",
    "max_hr_reserve",
    "risk_factor_count",
    "chest_pain_thal_interaction",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create engineered features from raw heart disease data."""
    df = df.copy()

    df["chol_age_ratio"] = df["chol"] / (df["age"] + 1)
    df["thalach_age_diff"] = df["thalach"] - df["age"]
    df["bp_pulse_product"] = df["trestbps"] * (df["thalach"] / 100)
    df["oldpeak_risk"] = (df["oldpeak"] > 1.0).astype(int)
    df["age_risk_bin"] = pd.cut(df["age"], bins=[0, 40, 55, 65, 120], labels=[0, 1, 2, 3]).astype(int)
    df["high_cholesterol_flag"] = (df["chol"] > 240).astype(int)
    df["high_bp_flag"] = (df["trestbps"] > 140).astype(int)
    df["max_hr_reserve"] = (220 - df["age"]) - df["thalach"]
    df["risk_factor_count"] = df[["sex", "fbs", "exang", "high_cholesterol_flag", "high_bp_flag"]].sum(axis=1)
    df["chest_pain_thal_interaction"] = df["cp"] * df["thal"]

    return df


def engineered_feature_reasons() -> dict:
    return {
        "chol_age_ratio": "Normalizes cholesterol by age because older patients often have higher baseline cholesterol.",
        "thalach_age_diff": "Highlights fitness by comparing max heart rate to age.",
        "bp_pulse_product": "Combines blood pressure with pulse-related capacity.",
        "oldpeak_risk": "Encodes high exercise-induced ST depression as a binary risk signal.",
        "age_risk_bin": "Groups age into clinically meaningful risk buckets.",
        "high_cholesterol_flag": "Flags cholesterol levels above a common clinical threshold.",
        "high_bp_flag": "Flags high resting blood pressure.",
        "max_hr_reserve": "Calculates remaining heart rate capacity beyond exercise max.",
        "risk_factor_count": "Aggregates binary risk markers into a single score.",
        "chest_pain_thal_interaction": "Captures interaction between chest pain type and thalassemia classification.",
    }
