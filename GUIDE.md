# Projet Data Science : prédiction du diabète

## 1. Le problème

À partir de mesures médicales simples (glucose, IMC, âge, antécédents...), estimer le risque qu'une patiente soit **diabétique (1)** ou **non diabétique (0)**, pour aider au dépistage précoce.

C'est un problème de **classification binaire**, avec des classes **déséquilibrées** (65 % / 35 %).

**Dataset** : Pima Indians Diabetes, 768 patientes, 8 variables + la cible `Outcome` (`data/diabetes.csv`).

| Variable | Signification |
|---|---|
| Pregnancies | nombre de grossesses |
| Glucose | taux de glucose dans le sang |
| BloodPressure | tension artérielle |
| SkinThickness | épaisseur de la peau (pli du triceps) |
| Insulin | taux d'insuline |
| BMI | indice de masse corporelle (IMC) |
| DiabetesPedigreeFunction | score d'antécédents familiaux de diabète |
| Age | âge |
| Outcome | **cible** : 1 = diabétique, 0 = non |

---

## 2. Organisation du projet

```
projet_diabete/
├── data/diabetes.csv           <- les données
├── projet_diabete.ipynb        <- notebook complet commenté (déjà exécuté)
├── main.py                     <- lance toute l'analyse en une commande
├── predict.py                  <- prédire pour une nouvelle patiente (ligne de commande)
├── diabete/                    <- le code, découpé en modules de fonctions
│   ├── config.py               <- chemins, colonnes, constantes
│   ├── data.py                 <- chargement, contrôle qualité, nettoyage, découpage
│   ├── balancing.py            <- NOUVEAU : équilibrage des classes (5 stratégies)
│   ├── simple_models.py        <- NOUVEAU : baseline et arbre de décision simple
│   ├── models.py               <- 5 modèles, validation croisée, GridSearch, seuil, sauvegarde
│   ├── visualization.py        <- tous les graphiques
│   ├── predict.py              <- prédiction + validation des valeurs saisies
│   └── report.py               <- génération du rapport Markdown
├── tests/test_diabete.py       <- 23 tests automatiques
├── images/                     <- 16 graphiques générés
├── results/                    <- rapport.md + tableaux CSV + règles de l'arbre
├── models/best_model.joblib    <- modèle entraîné et son seuil
├── requirements.txt            <- bibliothèques à installer
├── presentation_diabete.pptx   <- PowerPoint de présentation (16 slides, sans code)
└── GUIDE.md                    <- ce fichier
```

---

## 3. Installation et lancement

1. Installer Python 3.9 ou plus récent.
2. Ouvrir un terminal **dans le dossier `projet_diabete`**.
3. Installer les bibliothèques :

```
pip install -r requirements.txt
```

4. Lancer :

| Commande | Effet |
|---|---|
| `jupyter notebook projet_diabete.ipynb` | ouvre le notebook (menu *Kernel > Restart & Run All*) |
| `python main.py` | exécute toute l'analyse (environ 15 secondes) |
| `python main.py --skip-tuning` | idem sans GridSearchCV (plus rapide) |
| `python predict.py --glucose 150 --bmi 33.6 --age 50` | prédit le risque pour une patiente |
| `python -m pytest -v` | lance les 23 tests |

Pour `predict.py`, il faut avoir lancé `main.py` (ou le notebook) une fois pour créer le modèle. Les valeurs non données sont remplacées par la médiane. Exemple complet :

```
python predict.py --pregnancies 2 --glucose 120 --blood-pressure 70 --skin-thickness 25 --insulin 80 --bmi 28 --dpf 0.4 --age 35
```

---

## 4. Les bibliothèques utilisées

| Bibliothèque | Rôle dans le projet |
|---|---|
| **pandas** | charger le CSV, explorer, nettoyer, produire les tableaux de résultats |
| **numpy** | calcul numérique, valeurs manquantes (`np.nan`) |
| **matplotlib** | créer et sauvegarder les graphiques |
| **seaborn** | graphiques statistiques (countplot, boxplot, heatmap) |
| **scikit-learn** | pipelines, modèles, validation croisée, GridSearchCV, métriques, arbre de décision |
| **imbalanced-learn** | NOUVEAU : équilibrage des classes (SMOTE, sur et sous-échantillonnage) |
| **joblib** | sauvegarder et recharger le modèle entraîné |
| **jupyter** | exécuter le notebook |
| **pytest** | tests automatiques |

---

## 5. Les fonctions du projet

### `diabete/data.py`
| Fonction | Rôle |
|---|---|
| `load_data()` | charge le CSV et vérifie les colonnes |
| `data_quality_report()` | types, valeurs manquantes, zéros, valeurs uniques |
| `replace_invalid_zeros()` | remplace les 0 impossibles par `NaN` |
| `class_balance()` | effectif et proportion de chaque classe |
| `split_data()` | découpage train/test stratifié |

### `diabete/balancing.py` (nouveau)
| Fonction | Rôle |
|---|---|
| `make_sampler()` | crée le rééchantillonneur d'une stratégie (SMOTE, sur ou sous-échantillonnage) |
| `build_balanced_pipeline()` | imputation, normalisation, **rééquilibrage**, modèle |
| `get_balancing_pipelines()` | une Régression Logistique par stratégie (5 en tout) |
| `balancing_counts_table()` | effectifs des classes avant / après rééquilibrage |
| `cross_validate_balancing()` | compare les stratégies par validation croisée |
| `evaluate_balancing_on_test()` | évalue chaque stratégie sur le jeu de test |
| `test_metrics()` | accuracy, balanced accuracy, precision, recall, F1, ROC AUC, erreurs |

### `diabete/simple_models.py` (nouveau)
| Fonction | Rôle |
|---|---|
| `build_baseline()` | modèle qui prédit toujours la classe majoritaire |
| `build_simple_tree()` | arbre de décision de profondeur 3 |
| `get_simple_models()` | les deux modèles simples |
| `tree_rules()` | règles de l'arbre en texte lisible |
| `tree_depth_curve()` | score train / validation selon la profondeur (montre le sur-apprentissage) |

### `diabete/models.py`
| Fonction | Rôle |
|---|---|
| `build_pipeline()` | imputation médiane + normalisation + modèle |
| `get_models()` | les 5 modèles à comparer |
| `cross_validate_models()` | comparaison par validation croisée stratifiée à 5 plis |
| `tune_model()` | optimisation des hyperparamètres (GridSearchCV) |
| `get_oof_probabilities()` | probabilités « out-of-fold » pour choisir le seuil sans toucher au test |
| `find_best_threshold()` | seuil qui maximise le F2-score (priorité au recall) |
| `threshold_table()` | precision/recall/F1 pour plusieurs seuils |
| `evaluate_model()` | accuracy, precision, recall, F1, ROC AUC, matrice de confusion |
| `compute_permutation_importance()` | importance des variables, valable pour tout modèle |
| `save_model()` / `load_model()` | sauvegarde et rechargement du modèle |

### `diabete/visualization.py`
`plot_class_distribution`, `plot_histograms`, `plot_boxplots`, `plot_correlation`, `plot_missing_values`, `plot_model_comparison`, **`plot_balancing_effect`**, **`plot_balancing_comparison`**, **`plot_decision_tree`**, **`plot_tree_depth_curve`**, **`plot_final_summary`**, `plot_threshold_curve`, `plot_roc_curves`, `plot_precision_recall`, `plot_confusion_matrices`, `plot_feature_importance`

### `diabete/predict.py`
| Fonction | Rôle |
|---|---|
| `validate_patient()` | refuse les valeurs aberrantes ou les variables inconnues |
| `predict_patient()` | probabilité, prédiction et niveau de risque |
| `risk_level()` | « faible », « modéré » ou « élevé » |

---

## 6. Les étapes expliquées

1. **Contrôle qualité et nettoyage** : `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` et `BMI` contiennent des 0 impossibles médicalement. Ce sont des valeurs manquantes, remplacées par `NaN` puis par la médiane dans le Pipeline.
2. **Analyse exploratoire** : répartition de la cible (65 % / 35 %), histogrammes, valeurs manquantes, boxplots par classe, corrélations.
3. **Découpage** : 80 % train, 20 % test, `stratify=y` pour garder la proportion de diabétiques, `random_state=42` pour la reproductibilité.
4. **Comparaison de 5 modèles** par validation croisée sur le train : Régression Logistique, KNN, SVM, Random Forest, Gradient Boosting. Le test n'est pas touché.
5. **Équilibrage des données** (nouveau) : le train contient 400 non diabétiques pour 214 diabétiques. On compare 5 stratégies :

   | Stratégie | Principe |
   |---|---|
   | Sans équilibrage | référence |
   | Poids de classes | une erreur sur un diabétique coûte plus cher |
   | Sur-échantillonnage aléatoire | on duplique des diabétiques au hasard (400 / 400) |
   | SMOTE | on crée de nouveaux diabétiques synthétiques (400 / 400) |
   | Sous-échantillonnage aléatoire | on supprime des non diabétiques au hasard (214 / 214) |

   Le rééquilibrage est placé **dans le Pipeline** : il ne s'applique qu'aux données d'entraînement (et à chaque pli de la validation croisée), jamais au jeu de test.
6. **Modèle simple** (nouveau) : une **baseline** qui prédit toujours « non diabétique » (65 % d'accuracy mais aucune diabétique détectée), et un **arbre de décision de profondeur 3**, lisible comme une suite de questions. La courbe de profondeur justifie ce choix : au-delà de 3, l'arbre sur-apprend.
7. **Optimisation** : GridSearchCV sur le meilleur modèle (critère : ROC AUC).
8. **Réglage du seuil** : au lieu de 0.5, on cherche le seuil qui maximise le F2-score, choisi sur le train avec des probabilités out-of-fold.
9. **Évaluation finale** sur le test, utilisé une seule fois : métriques, synthèse de tous les modèles, matrices de confusion, courbes ROC et Precision-Recall.
10. **Interprétation et sauvegarde** : importance des variables par permutation, modèle `.joblib`, rapport `results/rapport.md`.

**Bonnes pratiques appliquées** (à citer au prof) :
- Pas de fuite de données : imputation, normalisation et rééquilibrage sont dans le Pipeline, donc appris sur le train seulement.
- Le jeu de test garde sa répartition réelle (jamais rééquilibré).
- Le seuil de décision est choisi sans utiliser le jeu de test.
- Plusieurs métriques (recall, precision, F1, balanced accuracy), car les classes sont déséquilibrées.
- Une baseline pour se situer, et un modèle simple et explicable.
- Code en fonctions, tests automatiques, résultats reproductibles.

---

## 7. Résultats (graine aléatoire 42)

### 7.1 Équilibrage : effectifs du train

| Stratégie | Non diabétiques | Diabétiques | % diabétiques |
|---|---|---|---|
| Sans équilibrage | 400 | 214 | 34.9 |
| Sur-échantillonnage aléatoire | 400 | 400 | 50.0 |
| SMOTE | 400 | 400 | 50.0 |
| Sous-échantillonnage aléatoire | 214 | 214 | 50.0 |

### 7.2 Équilibrage : validation croisée sur le train (5 plis)

| Stratégie | Recall | Precision | F1 | Balanced accuracy | ROC AUC |
|---|---|---|---|---|---|
| Sans équilibrage | 0.575 | 0.764 | 0.655 | 0.739 | 0.843 |
| Poids de classes | 0.701 | 0.649 | 0.672 | 0.748 | 0.844 |
| Sur-échantillonnage aléatoire | 0.729 | 0.648 | 0.684 | 0.757 | 0.841 |
| SMOTE | 0.724 | 0.658 | 0.689 | 0.761 | 0.843 |
| Sous-échantillonnage aléatoire | 0.724 | 0.638 | 0.677 | 0.751 | 0.843 |

**Lecture** : sans équilibrage, la precision est élevée mais seules 57 % des diabétiques sont détectées. Avec équilibrage, le recall monte à 70-73 % et la balanced accuracy progresse, au prix d'une precision un peu plus basse. Les 4 méthodes sont proches : l'important est de **rééquilibrer**, le choix de la méthode compte peu. Le ROC AUC ne change pas : l'équilibrage ne rend pas le modèle meilleur pour classer, il déplace le compromis entre recall et precision.

### 7.3 Équilibrage : jeu de test (seuil 0.5)

| Stratégie | Recall | Precision | F1 | Balanced accuracy | Faux négatifs | Faux positifs |
|---|---|---|---|---|---|---|
| Sans équilibrage | 0.500 | 0.600 | 0.545 | 0.660 | 27 | 18 |
| Poids de classes | 0.704 | 0.603 | 0.650 | 0.727 | 16 | 25 |
| Sur-échantillonnage aléatoire | 0.704 | 0.603 | 0.650 | 0.727 | 16 | 25 |
| SMOTE | 0.648 | 0.574 | 0.609 | 0.694 | 19 | 26 |
| Sous-échantillonnage aléatoire | 0.722 | 0.600 | 0.655 | 0.731 | 15 | 26 |

Le test contient 154 patientes dont 54 diabétiques : les écarts entre méthodes d'équilibrage (par exemple SMOTE contre poids de classes) sont dans le bruit statistique. SMOTE n'est pas meilleur que de simples poids de classes sur ce petit jeu de données.

### 7.4 Modèle simple : l'arbre de décision (profondeur 3)

Règles apprises (résumé) :
- Si **Glucose > 154,5** : diabétique.
- Si **Glucose entre 127,5 et 154,5** : diabétique si **IMC > 30** environ.
- Si **Glucose <= 127,5** : diabétique seulement si **âge > 27,5** et **IMC > 26,8**.

L'arbre complet est dans `images/14_arbre_decision.png` et `results/arbre_regles.txt`.

| Profondeur | ROC AUC train | ROC AUC validation |
|---|---|---|
| 1 | 0.724 | 0.710 |
| 2 | 0.800 | 0.767 |
| **3** | 0.852 | **0.796** |
| 4 | 0.878 | 0.782 |
| 6 | 0.904 | 0.793 |
| 10 | 0.908 | 0.789 |

Le score d'entraînement monte toujours, mais celui de validation plafonne dès la profondeur 3 : au-delà, l'arbre apprend le bruit (**sur-apprentissage**).

### 7.5 Comparaison des 5 modèles : validation croisée sur le train (5 plis)

| Modèle | Accuracy | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| Régression Logistique | 0.788 | 0.575 | 0.655 | 0.843 |
| SVM | 0.774 | 0.570 | 0.637 | 0.833 |
| Gradient Boosting | 0.756 | 0.598 | 0.631 | 0.821 |
| Random Forest | 0.774 | 0.608 | 0.653 | 0.820 |
| KNN | 0.730 | 0.565 | 0.594 | 0.784 |

Après GridSearchCV, la Régression Logistique (`C=0.1`, `class_weight="balanced"`) atteint un ROC AUC de 0.845. Remarque : le GridSearch a lui-même choisi les poids de classes équilibrés.

### 7.6 Synthèse finale sur le jeu de test (154 patientes)

| Modèle | Accuracy | Recall | Precision | F1 | Balanced accuracy | Faux négatifs | Faux positifs |
|---|---|---|---|---|---|---|---|
| Baseline (classe majoritaire) | 0.649 | 0.000 | 0.000 | 0.000 | 0.500 | 54 | 0 |
| Arbre de décision (profondeur 3) | 0.682 | 0.852 | 0.529 | 0.652 | 0.721 | 8 | 41 |
| Rég. Logistique sans équilibrage | 0.708 | 0.500 | 0.600 | 0.545 | 0.660 | 27 | 18 |
| Rég. Logistique + poids de classes | 0.734 | 0.704 | 0.603 | 0.650 | 0.727 | 16 | 25 |
| Rég. Logistique + SMOTE | 0.708 | 0.648 | 0.574 | 0.609 | 0.694 | 19 | 26 |
| **Modèle final (seuil 0.26)** | 0.675 | **0.944** | 0.520 | 0.671 | 0.737 | 3 | 47 |

**Lecture**
- La **baseline** a 65 % d'accuracy mais ne détecte aucune diabétique : l'accuracy seule est trompeuse.
- L'**équilibrage** fait passer le recall de la Régression Logistique de 50 % à 65-70 %.
- L'**arbre simple** détecte beaucoup de diabétiques mais fait plus de fausses alertes : il est moins précis, mais totalement lisible et explicable.
- Le **modèle final** (Régression Logistique optimisée avec seuil abaissé) détecte 51 diabétiques sur 54, au prix de 47 fausses alertes sur 100 non diabétiques. C'est un choix de dépistage : un examen de confirmation suit.

**Variables les plus importantes** : Glucose (très nettement), puis BMI, Pregnancies, DiabetesPedigreeFunction.

> Le jeu de test ne contient que 154 patientes, donc les pourcentages sont bruités. Si tu changes `RANDOM_STATE` dans `diabete/config.py`, les chiffres varient légèrement.

---

## 8. Limites et pistes d'amélioration

**Limites**
- Petit dataset (768 lignes), beaucoup de valeurs manquantes (Insulin : 374, SkinThickness : 227).
- SMOTE crée des patientes synthétiques : avec si peu de données, il n'apporte pas plus que de simples poids de classes.
- Population unique (femmes Pima, 21 ans et plus) : pas de généralisation possible.
- Outil pédagogique, il ne remplace pas un diagnostic médical.

**Pour aller plus loin**
- Imputation plus fine (`KNNImputer`, `IterativeImputer`)
- Validation croisée répétée, tests statistiques entre modèles et stratégies d'équilibrage
- Calibration des probabilités, étude de l'équité entre sous-groupes
- Interface web (Streamlit) pour saisir une patiente

---

## 9. Conseils pour la présentation

1. Commence par le **problème** et son utilité (dépistage précoce).
2. Montre les graphiques clés : répartition des classes, **équilibrage avant / après** (`12`), **effet de l'équilibrage** (`13`), **arbre de décision** (`14`), **synthèse finale** (`16`), matrices de confusion.
3. Explique **pourquoi le recall** compte plus que l'accuracy ici, et le rôle du seuil.
4. Montre la baseline : 65 % d'accuracy sans détecter personne.
5. Montre une démo en direct de `python predict.py`.
6. Cite les **limites** : cela montre que tu as compris.
7. Prépare les questions classiques :
   - Pourquoi ne rééquilibre-t-on **pas** le jeu de test ? (il doit refléter la réalité)
   - Pourquoi le rééquilibrage est-il dans le Pipeline ? (sinon des copies de patientes passent du train à la validation : fuite de données)
   - Quelle différence entre SMOTE et le sur-échantillonnage aléatoire ? (SMOTE crée de nouveaux points synthétiques au lieu de dupliquer)
   - Pourquoi un arbre de profondeur 3 ? (courbe de sur-apprentissage)
   - Pourquoi la médiane ? pourquoi `stratify` ? pourquoi la Régression Logistique gagne-t-elle ?

**Source des données** : Pima Indians Diabetes Database (National Institute of Diabetes and Digestive and Kidney Diseases), disponible sur Kaggle et le dépôt UCI.
