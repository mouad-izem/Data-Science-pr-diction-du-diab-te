"""Génération automatique du rapport de résultats (Markdown)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


def df_to_markdown(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    """Convertit un DataFrame en tableau Markdown (sans dépendance externe)."""
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lignes = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, idx in enumerate(df.index):
        cellules = [str(idx)]
        for j in range(df.shape[1]):
            v = df.iat[i, j]  # iat garde le type de la colonne (int reste int)
            est_float = isinstance(v, (float, np.floating))
            cellules.append(floatfmt.format(v) if est_float else str(v))
        lignes.append("| " + " | ".join(cellules) + " |")
    return "\n".join(lignes)


def generate_report(
    path: str | Path,
    cv_results: pd.DataFrame,
    best_name: str,
    best_params: dict,
    best_cv_score: float,
    metrics_default: dict,
    metrics_tuned: dict,
    importances: pd.Series,
    balancing_counts: pd.DataFrame | None = None,
    balancing_cv: pd.DataFrame | None = None,
    balancing_test: pd.DataFrame | None = None,
    tree_rules_text: str | None = None,
    final_summary: pd.DataFrame | None = None,
) -> Path:
    """Écrit results/rapport.md avec tous les résultats clés."""
    cv_aff = cv_results[["accuracy_moy", "recall_moy", "f1_moy", "roc_auc_moy"]].copy()
    cv_aff.columns = ["Accuracy", "Recall", "F1", "ROC AUC"]

    comp = pd.DataFrame(
        {"Seuil 0.5": metrics_default, f"Seuil optimisé ({metrics_tuned['seuil']})": metrics_tuned}
    ).T[["accuracy", "precision", "recall", "f1", "roc_auc",
         "faux_negatifs", "faux_positifs"]]
    comp[["faux_negatifs", "faux_positifs"]] = comp[["faux_negatifs", "faux_positifs"]].astype(int)
    comp.index.name = "Configuration"

    imp = importances.round(4).to_frame("Importance")
    imp.index.name = "Variable"

    sections = [f"""# Rapport de résultats - Prédiction du diabète

Généré le {date.today().isoformat()}

## 1. Comparaison des modèles (validation croisée 5 plis sur le train)

{df_to_markdown(cv_aff)}

Meilleur modèle selon le ROC AUC : **{best_name}**
"""]

    if balancing_counts is not None:
        bal_cv = balancing_cv[["recall_moy", "precision_moy", "f1_moy",
                               "balanced_accuracy_moy", "roc_auc_moy"]].copy()
        bal_cv.columns = ["Recall", "Precision", "F1", "Balanced accuracy", "ROC AUC"]
        bal_test = balancing_test[["recall", "precision", "f1", "balanced_accuracy",
                                   "faux_negatifs", "faux_positifs"]].copy()
        sections.append(f"""## 2. Équilibrage des données

Le train contient environ 65 % de non diabétiques et 35 % de diabétiques. On compare
5 stratégies avec une Régression Logistique. Le rééquilibrage n'est appliqué qu'aux
données d'entraînement (dans un Pipeline) : le jeu de test garde sa répartition réelle.

Effectifs du train avant / après :

{df_to_markdown(balancing_counts, floatfmt="{:.1f}")}

Validation croisée sur le train (moyennes) :

{df_to_markdown(bal_cv)}

Jeu de test (seuil 0.5) :

{df_to_markdown(bal_test)}
""")

    if tree_rules_text is not None:
        sections.append(f"""## 3. Modèle simple : arbre de décision (profondeur 3)

Règles de l'arbre (lisibles à l'oral) :

```
{tree_rules_text.strip()}
```
""")

    sections.append(f"""## 4. Optimisation des hyperparamètres (GridSearchCV)

- Modèle optimisé : {best_name}
- ROC AUC en validation croisée : {best_cv_score:.3f}
- Meilleurs paramètres : `{best_params}`

## 5. Évaluation finale du modèle optimisé sur le jeu de test

{df_to_markdown(comp)}

Le seuil optimisé est choisi sur le train (probabilités out-of-fold) en maximisant
le F2-score, qui privilégie le recall : en dépistage, rater un malade est plus grave
que faire un faux positif.
""")

    if final_summary is not None:
        fs = final_summary[["recall", "precision", "f1", "balanced_accuracy",
                            "roc_auc", "faux_negatifs", "faux_positifs"]]
        sections.append(f"""## 6. Synthèse sur le jeu de test : tous les modèles

{df_to_markdown(fs)}
""")

    sections.append(f"""## 7. Importance des variables (permutation)

{df_to_markdown(imp, floatfmt="{:.4f}")}

## 8. Limites

- Petit dataset (768 patientes), nombreuses valeurs manquantes (Insulin, SkinThickness).
- Population unique (femmes Pima, 21 ans et plus) : pas de généralisation possible.
- Jeu de test de 154 patientes : les métriques sont bruitées.
- Outil pédagogique, il ne remplace pas un diagnostic médical.
""")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sections), encoding="utf-8")
    return path
