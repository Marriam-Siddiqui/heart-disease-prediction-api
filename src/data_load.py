import urllib.request
from pathlib import Path
import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/sharmaroshan/Heart-UCI-Dataset/master/heart.csv"
DEFAULT_PATH = Path("data/heart_disease.csv")


def download_data(path: Path = DEFAULT_PATH) -> pd.DataFrame:
    """Download the UCI Heart Disease dataset if it is not already present."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        raw = urllib.request.urlopen(DATA_URL).read().decode("utf-8")
        path.write_text(raw, encoding="utf-8")
    return pd.read_csv(path)


def load_data(path: Path = DEFAULT_PATH) -> pd.DataFrame:
    """Load the dataset from disk and remove exact duplicate rows."""
    df = download_data(path) if not Path(path).exists() else pd.read_csv(path)
    df = df.copy()
    duplicate_count = int(df.duplicated().sum())
    if duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
    return df
