"""Modèles simples et interprétables, faciles à présenter.

- Baseline : prédit toujours la classe majoritaire. Elle montre pourquoi
  l'accuracy seule est trompeuse (65 % d'accuracy sans rien détecter).
- Arbre de décision peu profond (profondeur 3) : se lit comme une suite de
  questions « Glucose <= 127 ? », donc on peut l'expliquer à l'oral.

Pas de normalisation ici : un arbre n'en a pas besoin, et les seuils restent
dans les unités d'origine (mg/dL, kg/m²...), donc lisibles.
"""

from __future__ import annotations

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

from .config import CV_FOLDS, RANDOM_STATE

BASELINE_NAME = "Baseline (classe majoritaire)"
TREE_NAME = "Arbre de décision (profondeur 3)"


def build_baseline(random_state: int = RANDOM_STATE) -> Pipeline:
    """Modèle qui prédit toujours « non diabétique »."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DummyClassifier(strategy="most_frequent", random_state=random_state)),
    ])


def build_simple_tree(max_depth: int = 3, random_state: int = RANDOM_STATE) -> Pipeline:
    """Arbre de décision peu profond, avec poids de classes équilibrés."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=15,         # chaque feuille regroupe assez de patientes
            class_weight="balanced",     # compense le déséquilibre des classes
            random_state=random_state,
        )),
    ])


def get_simple_models(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    return {
        BASELINE_NAME: build_baseline(random_state),
        TREE_NAME: build_simple_tree(3, random_state),
    }


def tree_rules(tree_pipe: Pipeline, feature_names: list[str]) -> str:
    """Règles de l'arbre en texte (une ligne par condition)."""
    return export_text(tree_pipe.named_steps["model"], feature_names=list(feature_names))


def tree_depth_curve(X_train, y_train, depths=range(1, 11),
                     n_splits: int = CV_FOLDS) -> pd.DataFrame:
    """Score train et validation selon la profondeur : montre le sur-apprentissage.

    Au-delà d'une certaine profondeur, le score d'entraînement monte mais le score de
    validation stagne ou baisse : l'arbre apprend le bruit. Une profondeur faible
    est donc plus fiable ET plus lisible."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    lignes = []
    for d in depths:
        res = cross_validate(
            build_simple_tree(d), X_train, y_train, cv=cv, scoring="roc_auc",
            return_train_score=True, n_jobs=-1,
        )
        lignes.append({
            "profondeur": d,
            "roc_auc_train": res["train_score"].mean(),
            "roc_auc_validation": res["test_score"].mean(),
        })
    return pd.DataFrame(lignes).set_index("profondeur")
