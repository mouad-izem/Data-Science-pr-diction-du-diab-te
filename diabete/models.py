"""Modèles, validation croisée, optimisation, seuil de décision, sauvegarde."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import CV_FOLDS, MODEL_PATH, RANDOM_STATE

# Grilles d'hyperparamètres à tester pour chaque modèle (GridSearchCV).
PARAM_GRIDS: dict[str, dict] = {
    "Régression Logistique": {
        "model__C": [0.01, 0.1, 1, 10],
        "model__class_weight": [None, "balanced"],
    },
    "KNN": {
        "model__n_neighbors": [3, 5, 7, 11, 15],
        "model__weights": ["uniform", "distance"],
    },
    "SVM": {
        "model__estimator__C": [0.1, 1, 10],
        "model__estimator__gamma": ["scale", 0.01, 0.1],
    },
    "Random Forest": {
        "model__n_estimators": [200, 400],
        "model__max_depth": [None, 5, 8],
        "model__min_samples_leaf": [1, 3, 5],
    },
    "Gradient Boosting": {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.03, 0.1],
        "model__max_depth": [2, 3],
    },
}


def build_pipeline(estimator) -> Pipeline:
    """Pipeline : imputation (médiane) -> normalisation -> modèle.

    L'imputation est apprise sur les données d'entraînement uniquement,
    ce qui évite la fuite de données (data leakage).
    """
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def get_models(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Retourne les 5 modèles à comparer, chacun dans son pipeline."""
    return {
        "Régression Logistique": build_pipeline(LogisticRegression(max_iter=1000)),
        "KNN": build_pipeline(KNeighborsClassifier()),
        # SVC n'a pas de predict_proba natif fiable : on le calibre (CalibratedClassifierCV)
        "SVM": build_pipeline(
            CalibratedClassifierCV(SVC(random_state=random_state), ensemble=False, cv=5)
        ),
        "Random Forest": build_pipeline(
            RandomForestClassifier(n_estimators=200, random_state=random_state)
        ),
        "Gradient Boosting": build_pipeline(
            GradientBoostingClassifier(random_state=random_state)
        ),
    }


def _cv(n_splits: int = CV_FOLDS, random_state: int = RANDOM_STATE) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def cross_validate_models(
    models: dict[str, Pipeline], X, y, n_splits: int = CV_FOLDS
) -> pd.DataFrame:
    """Compare les modèles par validation croisée stratifiée (moyenne et écart-type)."""
    scoring = {
        "accuracy": "accuracy",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    lignes = []
    for nom, pipe in models.items():
        res = cross_validate(pipe, X, y, cv=_cv(n_splits), scoring=scoring, n_jobs=-1)
        ligne = {"Modèle": nom}
        for m in scoring:
            ligne[f"{m}_moy"] = res[f"test_{m}"].mean()
            ligne[f"{m}_std"] = res[f"test_{m}"].std()
        lignes.append(ligne)
    return (
        pd.DataFrame(lignes)
        .set_index("Modèle")
        .sort_values("roc_auc_moy", ascending=False)
    )


def tune_model(
    pipe: Pipeline, param_grid: dict, X, y, scoring: str = "roc_auc",
    n_splits: int = CV_FOLDS,
) -> GridSearchCV:
    """Cherche les meilleurs hyperparamètres avec GridSearchCV."""
    grille = GridSearchCV(
        pipe, param_grid, scoring=scoring, cv=_cv(n_splits), n_jobs=-1, refit=True
    )
    grille.fit(X, y)
    return grille


def get_oof_probabilities(pipe: Pipeline, X, y, n_splits: int = CV_FOLDS) -> np.ndarray:
    """Probabilités « out-of-fold » : chaque ligne est prédite par un modèle
    qui ne l'a jamais vue pendant son entraînement."""
    return cross_val_predict(
        pipe, X, y, cv=_cv(n_splits), method="predict_proba", n_jobs=-1
    )[:, 1]


def threshold_table(y_true, proba, thresholds=None) -> pd.DataFrame:
    """Precision, recall et F1 pour une série de seuils de décision."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.1, 0.91, 0.05), 2)
    lignes = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        lignes.append(
            {
                "seuil": t,
                "precision": precision_score(y_true, pred, zero_division=0),
                "recall": recall_score(y_true, pred),
                "f1": f1_score(y_true, pred),
            }
        )
    return pd.DataFrame(lignes)


def find_best_threshold(y_true, proba, beta: float = 2.0) -> tuple[float, float]:
    """Seuil qui maximise le F-beta (beta=2 : le recall compte 2x plus que la
    precision, logique en médecine où rater un malade est plus grave)."""
    precision, recall, seuils = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]  # un point de moins que les seuils
    b2 = beta**2
    denom = b2 * precision + recall
    f_beta = np.divide(
        (1 + b2) * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0
    )
    i = int(np.argmax(f_beta))
    return float(seuils[i]), float(f_beta[i])


def evaluate_model(pipe: Pipeline, X, y, threshold: float = 0.5) -> dict:
    """Calcule toutes les métriques d'évaluation pour un seuil donné."""
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "seuil": round(float(threshold), 3),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "vrais_negatifs": int(tn),
        "faux_positifs": int(fp),
        "faux_negatifs": int(fn),
        "vrais_positifs": int(tp),
    }


def compute_permutation_importance(
    pipe: Pipeline, X, y, n_repeats: int = 15, random_state: int = RANDOM_STATE
) -> pd.Series:
    """Importance des variables par permutation (valable pour tous les modèles)."""
    res = permutation_importance(
        pipe, X, y, n_repeats=n_repeats, random_state=random_state,
        scoring="roc_auc", n_jobs=-1,
    )
    return pd.Series(res.importances_mean, index=X.columns).sort_values(ascending=False)


def save_model(pipe: Pipeline, threshold: float, features: list[str],
               path: str | Path = MODEL_PATH, metrics: dict | None = None) -> Path:
    """Sauvegarde le modèle + son seuil de décision dans un fichier .joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": pipe, "threshold": threshold, "features": features,
         "metrics": metrics or {}},
        path,
    )
    return path


def load_model(path: str | Path = MODEL_PATH) -> dict:
    """Recharge un modèle sauvegardé avec save_model()."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {path}. Lance d'abord : python main.py"
        )
    return joblib.load(path)
