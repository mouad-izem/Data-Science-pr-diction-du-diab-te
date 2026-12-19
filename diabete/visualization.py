"""Fonctions de visualisation. Chaque fonction retourne la figure et la
sauvegarde si `save_path` est fourni."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)
from sklearn.tree import plot_tree

from .config import FEATURES, TARGET

sns.set_theme(style="whitegrid")


def _with_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute une colonne texte lisible pour la cible (0/1 -> libellés)."""
    return df.assign(
        Diagnostic=df[TARGET].map({0: "Non diabétique", 1: "Diabétique"})
    )


def _save(fig, save_path):
    fig.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_class_distribution(df: pd.DataFrame, save_path=None):
    """Répartition des classes (0 = non diabétique, 1 = diabétique)."""
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(x="Diagnostic", data=_with_labels(df), ax=ax,
                  order=["Non diabétique", "Diabétique"])
    ax.set_xlabel("")
    ax.set_title("Répartition des patientes")
    for c in ax.containers:
        ax.bar_label(c)
    return _save(fig, save_path)


def plot_histograms(df: pd.DataFrame, save_path=None):
    """Histogrammes de toutes les variables explicatives."""
    axes = df[FEATURES].hist(bins=20, figsize=(12, 8))
    fig = axes.ravel()[0].get_figure()
    fig.suptitle("Distribution des variables")
    return _save(fig, save_path)


def plot_boxplots(df: pd.DataFrame, columns=("Glucose", "BMI", "Age"), save_path=None):
    """Boxplots de quelques variables selon la classe."""
    fig, axes = plt.subplots(1, len(columns), figsize=(4.5 * len(columns), 4))
    data = _with_labels(df)
    for ax, col in zip(axes, columns):
        sns.boxplot(x="Diagnostic", y=col, data=data, ax=ax,
                    order=["Non diabétique", "Diabétique"])
        ax.set_xlabel("")
        ax.set_title(f"{col} selon le diagnostic")
    return _save(fig, save_path)


def plot_correlation(df: pd.DataFrame, save_path=None):
    """Matrice de corrélation."""
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Matrice de corrélation")
    return _save(fig, save_path)


def plot_missing_values(df: pd.DataFrame, save_path=None):
    """Nombre de valeurs manquantes par variable (après remplacement des 0)."""
    manquantes = df[FEATURES].isna().sum().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    manquantes.plot(kind="barh", ax=ax)
    ax.set_title("Valeurs manquantes par variable")
    ax.set_xlabel("Nombre de lignes")
    return _save(fig, save_path)


def plot_model_comparison(cv_results: pd.DataFrame, save_path=None):
    """Compare les modèles (validation croisée) avec barres d'erreur."""
    metriques = ["accuracy", "recall", "f1", "roc_auc"]
    moy = cv_results[[f"{m}_moy" for m in metriques]]
    std = cv_results[[f"{m}_std" for m in metriques]]
    moy.columns = metriques
    std.columns = metriques
    fig, ax = plt.subplots(figsize=(10, 5))
    moy.plot(kind="bar", yerr=std, ax=ax, capsize=3, rot=20)
    ax.set_ylim(0, 1)
    ax.set_xlabel("")
    ax.set_ylabel("Score (moyenne sur 5 plis)")
    ax.set_title("Comparaison des modèles par validation croisée")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False)
    return _save(fig, save_path)


def plot_confusion_matrices(pipes: dict, X_test, y_test, thresholds=None, save_path=None):
    """Matrices de confusion de plusieurs modèles côte à côte.

    `thresholds` : dict nom -> seuil (0.5 par défaut)."""
    thresholds = thresholds or {}
    fig, axes = plt.subplots(1, len(pipes), figsize=(5 * len(pipes), 4))
    axes = [axes] if len(pipes) == 1 else axes
    for ax, (nom, pipe) in zip(axes, pipes.items()):
        t = thresholds.get(nom, 0.5)
        pred = (pipe.predict_proba(X_test)[:, 1] >= t).astype(int)
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, ax=ax, colorbar=False,
            display_labels=["Non diabétique", "Diabétique"],
        )
        ax.set_title(nom)
    return _save(fig, save_path)


def plot_roc_curves(pipes: dict, X_test, y_test, save_path=None):
    """Courbes ROC de plusieurs modèles sur le même graphique."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for nom, pipe in pipes.items():
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=ax, name=nom)
    ax.plot([0, 1], [0, 1], "k--", label="Hasard")
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs (recall)")
    ax.set_title("Courbes ROC (jeu de test)")
    ax.legend(loc="lower right", fontsize=7.5)
    return _save(fig, save_path)


def plot_precision_recall(pipes: dict, X_test, y_test, save_path=None):
    """Courbes precision-recall de plusieurs modèles."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for nom, pipe in pipes.items():
        PrecisionRecallDisplay.from_estimator(pipe, X_test, y_test, ax=ax, name=nom)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Courbes Precision-Recall (jeu de test)")
    ax.legend(loc="upper right", fontsize=7.5)
    return _save(fig, save_path)


def plot_threshold_curve(table: pd.DataFrame, best_threshold: float, save_path=None):
    """Precision / recall / F1 en fonction du seuil de décision."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for col in ["precision", "recall", "f1"]:
        ax.plot(table["seuil"], table[col], marker="o", label=col)
    ax.axvline(best_threshold, color="k", linestyle="--",
               label=f"seuil choisi = {best_threshold:.2f}")
    ax.set_xlabel("Seuil de décision")
    ax.set_ylabel("Score")
    ax.set_title("Effet du seuil de décision (validation croisée sur le train)")
    ax.legend()
    return _save(fig, save_path)


def plot_feature_importance(importances: pd.Series, save_path=None):
    """Importance des variables (par permutation)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    importances.sort_values().plot(kind="barh", ax=ax)
    ax.set_title("Importance des variables (permutation, perte de ROC AUC)")
    return _save(fig, save_path)


def _wrap_xticks(ax, width: int = 16):
    """Coupe les libellés trop longs de l'axe x sur plusieurs lignes."""
    import textwrap

    labels = [textwrap.fill(t.get_text(), width) for t in ax.get_xticklabels()]
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=0)


def plot_balancing_effect(counts_table: pd.DataFrame, save_path=None):
    """Effectifs des deux classes dans le train, avant et après rééquilibrage."""
    fig, ax = plt.subplots(figsize=(10, 5))
    counts_table[["Non diabétiques", "Diabétiques"]].plot(
        kind="bar", ax=ax, color=["#4C72B0", "#DD8452"], width=0.75
    )
    for c in ax.containers:
        ax.bar_label(c, padding=2)
    _wrap_xticks(ax)
    ax.set_xlabel("")
    ax.set_ylabel("Nombre de patientes (train)")
    ax.set_title("Équilibre des classes dans le train : avant et après")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    return _save(fig, save_path)


def plot_balancing_comparison(table: pd.DataFrame, save_path=None,
                              title="Effet de l'équilibrage (validation croisée)"):
    """Compare les stratégies d'équilibrage : recall, precision, F1, balanced accuracy.

    `table` : une ligne par stratégie, colonnes recall / precision / f1 /
    balanced_accuracy (valeurs entre 0 et 1)."""
    cols = ["recall", "precision", "f1", "balanced_accuracy"]
    noms = {"recall": "Recall", "precision": "Precision", "f1": "F1",
            "balanced_accuracy": "Balanced accuracy"}
    data = table[cols].rename(columns=noms)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    data.plot(kind="bar", ax=ax, width=0.8)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7.5, padding=2)
    _wrap_xticks(ax)
    ax.set_ylim(0, 1)
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False)
    return _save(fig, save_path)


def plot_decision_tree(tree_pipe, feature_names, save_path=None):
    """Dessine l'arbre de décision simple (lisible à l'oral)."""
    fig, ax = plt.subplots(figsize=(15, 7))
    plot_tree(
        tree_pipe.named_steps["model"], feature_names=list(feature_names),
        class_names=["Non diabétique", "Diabétique"], filled=True, rounded=True,
        impurity=False, precision=1, fontsize=9, ax=ax,
    )
    ax.set_title("Arbre de décision simple (profondeur 3)")
    return _save(fig, save_path)


def plot_tree_depth_curve(curve: pd.DataFrame, chosen_depth: int = 3, save_path=None):
    """ROC AUC (train et validation) selon la profondeur de l'arbre."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(curve.index, curve["roc_auc_train"], marker="o", label="Entraînement")
    ax.plot(curve.index, curve["roc_auc_validation"], marker="o", label="Validation")
    ax.axvline(chosen_depth, color="k", linestyle="--", label=f"profondeur choisie = {chosen_depth}")
    ax.set_xlabel("Profondeur maximale de l'arbre")
    ax.set_ylabel("ROC AUC")
    ax.set_title("Sur-apprentissage : l'arbre profond apprend le bruit")
    ax.set_xticks(list(curve.index))
    ax.legend()
    return _save(fig, save_path)


def plot_final_summary(table: pd.DataFrame, save_path=None):
    """Synthèse finale sur le jeu de test : tous les modèles côte à côte."""
    return plot_balancing_comparison(
        table, save_path, title="Synthèse sur le jeu de test : tous les modèles"
    )
