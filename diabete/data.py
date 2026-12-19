"""Chargement, contrôle qualité, nettoyage et découpage des données."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    DATA_PATH,
    FEATURES,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    ZERO_AS_MISSING,
)


def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Charge le CSV et vérifie que toutes les colonnes attendues sont présentes."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier de données introuvable : {path}")

    df = pd.read_csv(path)
    attendues = FEATURES + [TARGET]
    manquantes = [c for c in attendues if c not in df.columns]
    if manquantes:
        raise ValueError(f"Colonnes manquantes dans le CSV : {manquantes}")
    return df


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Résume la qualité des données : types, NaN, zéros, valeurs uniques."""
    return pd.DataFrame(
        {
            "type": df.dtypes.astype(str),
            "valeurs_manquantes": df.isna().sum(),
            "pct_manquantes": (df.isna().mean() * 100).round(1),
            "nb_zeros": (df == 0).sum(),
            "valeurs_uniques": df.nunique(),
        }
    )


def replace_invalid_zeros(
    df: pd.DataFrame, columns: list[str] = ZERO_AS_MISSING
) -> pd.DataFrame:
    """Remplace les 0 impossibles (glucose = 0...) par NaN. Retourne une copie."""
    propre = df.copy()
    propre[columns] = propre[columns].replace(0, np.nan)
    return propre


def class_balance(df: pd.DataFrame) -> pd.DataFrame:
    """Effectif et proportion de chaque classe de la cible."""
    comptes = df[TARGET].value_counts().sort_index()
    return pd.DataFrame(
        {"effectif": comptes, "proportion": (comptes / comptes.sum()).round(3)}
    )


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    """Sépare en train / test, en gardant la même proportion de diabétiques."""
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
