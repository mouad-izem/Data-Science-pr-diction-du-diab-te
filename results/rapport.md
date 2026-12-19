# Rapport de résultats - Prédiction du diabète

Généré le 2026-12-08

## 1. Comparaison des modèles (validation croisée 5 plis sur le train)

| Modèle | Accuracy | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| Régression Logistique | 0.788 | 0.575 | 0.655 | 0.843 |
| SVM | 0.774 | 0.570 | 0.637 | 0.833 |
| Gradient Boosting | 0.754 | 0.598 | 0.629 | 0.821 |
| Random Forest | 0.774 | 0.608 | 0.653 | 0.820 |
| KNN | 0.730 | 0.565 | 0.594 | 0.784 |

Meilleur modèle selon le ROC AUC : **Régression Logistique**

## 2. Équilibrage des données

Le train contient environ 65 % de non diabétiques et 35 % de diabétiques. On compare
5 stratégies avec une Régression Logistique. Le rééquilibrage n'est appliqué qu'aux
données d'entraînement (dans un Pipeline) : le jeu de test garde sa répartition réelle.

Effectifs du train avant / après :

| Stratégie | Non diabétiques | Diabétiques | Total | % diabétiques |
|---|---|---|---|---|
| Sans équilibrage | 400 | 214 | 614 | 34.9 |
| Sur-échantillonnage aléatoire | 400 | 400 | 800 | 50.0 |
| SMOTE | 400 | 400 | 800 | 50.0 |
| Sous-échantillonnage aléatoire | 214 | 214 | 428 | 50.0 |

Validation croisée sur le train (moyennes) :

| Stratégie | Recall | Precision | F1 | Balanced accuracy | ROC AUC |
|---|---|---|---|---|---|
| Sans équilibrage | 0.575 | 0.764 | 0.655 | 0.739 | 0.843 |
| Poids de classes | 0.701 | 0.649 | 0.672 | 0.748 | 0.844 |
| Sur-échantillonnage aléatoire | 0.729 | 0.648 | 0.684 | 0.757 | 0.841 |
| SMOTE | 0.724 | 0.658 | 0.689 | 0.761 | 0.843 |
| Sous-échantillonnage aléatoire | 0.724 | 0.638 | 0.677 | 0.751 | 0.843 |

Jeu de test (seuil 0.5) :

| Stratégie | recall | precision | f1 | balanced_accuracy | faux_negatifs | faux_positifs |
|---|---|---|---|---|---|---|
| Sans équilibrage | 0.500 | 0.600 | 0.545 | 0.660 | 27 | 18 |
| Poids de classes | 0.704 | 0.603 | 0.650 | 0.727 | 16 | 25 |
| Sur-échantillonnage aléatoire | 0.704 | 0.603 | 0.650 | 0.727 | 16 | 25 |
| SMOTE | 0.648 | 0.574 | 0.609 | 0.694 | 19 | 26 |
| Sous-échantillonnage aléatoire | 0.722 | 0.600 | 0.655 | 0.731 | 15 | 26 |

## 3. Modèle simple : arbre de décision (profondeur 3)

Règles de l'arbre (lisibles à l'oral) :

```
|--- Glucose <= 127.50
|   |--- Age <= 27.50
|   |   |--- BMI <= 31.30
|   |   |   |--- class: 0
|   |   |--- BMI >  31.30
|   |   |   |--- class: 0
|   |--- Age >  27.50
|   |   |--- BMI <= 26.80
|   |   |   |--- class: 0
|   |   |--- BMI >  26.80
|   |   |   |--- class: 1
|--- Glucose >  127.50
|   |--- Glucose <= 154.50
|   |   |--- BMI <= 29.95
|   |   |   |--- class: 0
|   |   |--- BMI >  29.95
|   |   |   |--- class: 1
|   |--- Glucose >  154.50
|   |   |--- BMI <= 29.85
|   |   |   |--- class: 1
|   |   |--- BMI >  29.85
|   |   |   |--- class: 1
```

## 4. Optimisation des hyperparamètres (GridSearchCV)

- Modèle optimisé : Régression Logistique
- ROC AUC en validation croisée : 0.845
- Meilleurs paramètres : `{'model__C': 0.1, 'model__class_weight': 'balanced'}`

## 5. Évaluation finale du modèle optimisé sur le jeu de test

| Configuration | accuracy | precision | recall | f1 | roc_auc | faux_negatifs | faux_positifs |
|---|---|---|---|---|---|---|---|
| Seuil 0.5 | 0.708 | 0.571 | 0.667 | 0.615 | 0.810 | 18 | 27 |
| Seuil optimisé (0.256) | 0.675 | 0.520 | 0.944 | 0.671 | 0.810 | 3 | 47 |

Le seuil optimisé est choisi sur le train (probabilités out-of-fold) en maximisant
le F2-score, qui privilégie le recall : en dépistage, rater un malade est plus grave
que faire un faux positif.

## 6. Synthèse sur le jeu de test : tous les modèles

| Modèle | recall | precision | f1 | balanced_accuracy | roc_auc | faux_negatifs | faux_positifs |
|---|---|---|---|---|---|---|---|
| Baseline (classe majoritaire) | 0.000 | 0.000 | 0.000 | 0.500 | 0.500 | 54 | 0 |
| Arbre de décision (profondeur 3) | 0.852 | 0.529 | 0.652 | 0.721 | 0.784 | 8 | 41 |
| Rég. Logistique sans équilibrage | 0.500 | 0.600 | 0.545 | 0.660 | 0.813 | 27 | 18 |
| Rég. Logistique + poids de classes | 0.704 | 0.603 | 0.650 | 0.727 | 0.813 | 16 | 25 |
| Rég. Logistique + SMOTE | 0.648 | 0.574 | 0.609 | 0.694 | 0.811 | 19 | 26 |
| Modèle final (seuil 0.26) | 0.944 | 0.520 | 0.671 | 0.737 | 0.810 | 3 | 47 |

## 7. Importance des variables (permutation)

| Variable | Importance |
|---|---|
| Glucose | 0.1495 |
| BMI | 0.0270 |
| Pregnancies | 0.0239 |
| DiabetesPedigreeFunction | 0.0121 |
| Age | 0.0053 |
| Insulin | 0.0010 |
| SkinThickness | 0.0002 |
| BloodPressure | 0.0001 |

## 8. Limites

- Petit dataset (768 patientes), nombreuses valeurs manquantes (Insulin, SkinThickness).
- Population unique (femmes Pima, 21 ans et plus) : pas de généralisation possible.
- Jeu de test de 154 patientes : les métriques sont bruitées.
- Outil pédagogique, il ne remplace pas un diagnostic médical.
