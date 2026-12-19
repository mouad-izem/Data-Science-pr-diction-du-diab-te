"""Équilibrage des classes : comparaison de plusieurs stratégies.

Le dataset contient environ 65 % de non diabétiques et 35 % de diabétiques.
Un modèle entraîné tel quel a tendance à favoriser la classe majoritaire
(il rate des diabétiques). On compare donc 5 stratégies :

- Sans équilibrage                : référence
- Poids de classes                : les erreurs sur la classe rare coûtent plus cher
- Sur-échantillonnage aléatoire   : on duplique des diabétiques au hasard
- SMOTE                           : on crée de NOUVEAUX diabétiques synthétiques
- Sous-échantillonnage aléatoire  : on supprime des non diabétiques au hasard

Point clé : le rééquilibrage ne touche QUE les données d'entraînement. Il est
placé dans un Pipeline (imblearn), donc appliqué à chaque pli de la validation
croisée sur le train seulement. Le jeu de test garde sa répartition réelle.
"""

from __future__ import annotations

import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler

from .config import CV_FOLDS, RANDOM_STATE

STRATEGY_NAMES = [
    "Sans équilibrage",
    "Poids de classes",
    "Sur-échantillonnage aléatoire",
    "SMOTE",
    "Sous-échantillonnage aléatoire",
]


def make_sampler(name: str, random_state: int = RANDOM_STATE):
    """Retourne un NOUVEL objet de rééchantillonnage (ou None) pour la stratégie."""
    if name == "Sur-échantillonnage aléatoire":
        return RandomOverSampler(random_state=random_state)
    if name == "SMOTE":
        return SMOTE(random_state=random_state)
    if name == "Sous-échantillonnage aléatoire":
        return RandomUnderSampler(random_state=random_state)
    return None  # "Sans équilibrage" et "Poids de classes"


def make_class_weight(name: str):
    """'balanced' uniquement pour la stratégie « Poids de classes »."""
    return "balanced" if name == "Poids de classes" else None


def build_balanced_pipeline(estimator, sampler=None) -> ImbPipeline:
    """Pipeline : imputation -> normalisation -> [rééchantillonnage] -> modèle.

    Le rééchantillonnage n'est actif qu'au `fit` : au `predict`, il est ignoré."""
    etapes = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if sampler is not None:
        etapes.append(("sampler", sampler))
    etapes.append(("model", estimator))
    return ImbPipeline(etapes)


def get_balancing_pipelines(random_state: int = RANDOM_STATE) -> dict[str, ImbPipeline]:
    """Une Régression Logistique par stratégie d'équilibrage."""
    pipes = {}
    for nom in STRATEGY_NAMES:
        modele = LogisticRegression(
            max_iter=1000, class_weight=make_class_weight(nom), random_state=random_state
        )
        pipes[nom] = build_balanced_pipeline(modele, make_sampler(nom, random_state))
    return pipes


def class_counts_after_resampling(X_train, y_train, name: str,
                                  random_state: int = RANDOM_STATE) -> pd.Series:
    """Effectifs des classes (0, 1) dans le train APRÈS rééchantillonnage."""
    sampler = make_sampler(name, random_state)
    if sampler is None:
        return y_train.value_counts().sort_index()
    X_imp = SimpleImputer(strategy="median").fit_transform(X_train)
    _, y_res = sampler.fit_resample(X_imp, y_train)
    return pd.Series(y_res).value_counts().sort_index()


def balancing_counts_table(X_train, y_train) -> pd.DataFrame:
    """Tableau « avant / après » : effectifs des deux classes pour chaque stratégie."""
    lignes = {}
    for nom in ["Sans équilibrage", "Sur-échantillonnage aléatoire", "SMOTE",
                "Sous-échantillonnage aléatoire"]:
        c = class_counts_after_resampling(X_train, y_train, nom)
        lignes[nom] = {"Non diabétiques": int(c[0]), "Diabétiques": int(c[1])}
    tableau = pd.DataFrame(lignes).T
    tableau["Total"] = tableau.sum(axis=1)
    tableau["% diabétiques"] = (tableau["Diabétiques"] / tableau["Total"] * 100).round(1)
    tableau.index.name = "Stratégie"
    return tableau


def cross_validate_balancing(pipes: dict, X_train, y_train,
                             n_splits: int = CV_FOLDS) -> pd.DataFrame:
    """Compare les stratégies par validation croisée stratifiée sur le train."""
    scoring = {
        "balanced_accuracy": "balanced_accuracy",
        "recall": "recall",
        "precision": "precision",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    lignes = []
    for nom, pipe in pipes.items():
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        ligne = {"Stratégie": nom}
        for m in scoring:
            ligne[f"{m}_moy"] = res[f"test_{m}"].mean()
            ligne[f"{m}_std"] = res[f"test_{m}"].std()
        lignes.append(ligne)
    return pd.DataFrame(lignes).set_index("Stratégie")


def test_metrics(pipe, X_test, y_test, threshold: float = 0.5) -> dict:
    """Métriques sur le jeu de test (modèle déjà entraîné)."""
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "faux_negatifs": int(fn),
        "faux_positifs": int(fp),
    }


def evaluate_balancing_on_test(pipes: dict, X_train, y_train, X_test, y_test) -> pd.DataFrame:
    """Entraîne chaque stratégie sur le train complet puis évalue sur le test."""
    lignes = {}
    for nom, pipe in pipes.items():
        pipe.fit(X_train, y_train)
        lignes[nom] = test_metrics(pipe, X_test, y_test)
    tableau = pd.DataFrame(lignes).T
    tableau[["faux_negatifs", "faux_positifs"]] = tableau[
        ["faux_negatifs", "faux_positifs"]].astype(int)
    tableau.index.name = "Stratégie"
    return tableau
