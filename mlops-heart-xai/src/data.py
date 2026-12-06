"""Chargement et préparation du jeu UCI Heart Disease (Cleveland)."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_PATH, FEATURES, TARGET, RANDOM_STATE, TEST_SIZE


def load_data(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, na_values="?")
    # 6 patients ont 'ca' ou 'thal' manquant : on les retire (pratique courante sur ce jeu)
    df = df.dropna().reset_index(drop=True)
    df[TARGET] = (df[TARGET] > 0).astype(int)
    for col in ["ca", "thal"]:
        df[col] = df[col].astype(int)
    return df


def split_data(df: pd.DataFrame):
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
