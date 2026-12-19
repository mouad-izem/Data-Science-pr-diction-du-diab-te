# Data-Science-pr-diction-du-diab-te
Développement d'un modèle de Machine Learning avec Python pour prédire le risque de diabète à partir de données médicales. Le projet comprend le prétraitement des données, l'analyse exploratoire, l'entraînement et l'évaluation de plusieurs algorithmes de classification avec Scikit-learn.
# Prédiction du diabète avec le Machine Learning
# Diabetes Prediction with Machine Learning

🇫🇷 [Français](#-français) | 🇬🇧 [English](#-english)

![Synthèse finale](images/16_synthese_finale.png)

---

## 🇫🇷 Français

### Présentation
Projet de Data Science qui estime le risque qu'une patiente soit **diabétique** à partir de mesures médicales simples (glucose, IMC, âge, antécédents familiaux...). C'est un problème de **classification binaire** avec des classes **déséquilibrées** (65 % / 35 %), pensé comme un outil de **dépistage précoce**.

- **Données** : Pima Indians Diabetes (768 patientes, 8 variables + la cible `Outcome`)
- **Langage** : Python 3.9+
- **Bibliothèques** : pandas, numpy, matplotlib, seaborn, scikit-learn, imbalanced-learn, joblib, pytest

### Ce que fait le projet
1. Contrôle qualité et nettoyage (les 0 impossibles en glucose, tension, insuline, etc. sont traités comme des valeurs manquantes, remplacées par la médiane)
2. Analyse exploratoire (histogrammes, boxplots, corrélations)
3. Découpage train / test (80 / 20, stratifié, `random_state=42`)
4. Comparaison de 5 modèles par validation croisée : Régression Logistique, KNN, SVM, Random Forest, Gradient Boosting
5. Équilibrage des classes : poids de classes, sur-échantillonnage, SMOTE, sous-échantillonnage
6. Modèle simple et explicable : baseline et arbre de décision de profondeur 3
7. Optimisation des hyperparamètres (`GridSearchCV`)
8. Choix du seuil de décision (F2-score, probabilités out-of-fold)
9. Évaluation finale sur le jeu de test et interprétation (importance des variables)
10. Sauvegarde du modèle (`joblib`) et script de prédiction

### Résultats (jeu de test : 154 patientes dont 54 diabétiques)

| Modèle | Recall | Precision | F1 | Faux négatifs | Faux positifs |
|---|---|---|---|---|---|
| Baseline (toujours « non ») | 0,000 | 0,000 | 0,000 | 54 | 0 |
| Arbre de décision (profondeur 3) | 0,852 | 0,529 | 0,652 | 8 | 41 |
| Rég. Logistique sans équilibrage | 0,500 | 0,600 | 0,545 | 27 | 18 |
| Rég. Logistique + poids de classes | 0,704 | 0,603 | 0,650 | 16 | 25 |
| **Modèle final (seuil 0,26)** | **0,944** | 0,520 | 0,671 | **3** | 47 |

- Le **modèle final** (Régression Logistique, `C=0.1`, `class_weight="balanced"`, seuil 0,26) détecte **51 diabétiques sur 54**, au prix de fausses alertes : un choix de dépistage, où un examen de confirmation suit.
- La **baseline** a 65 % d'accuracy mais ne détecte aucune malade : l'accuracy seule est trompeuse.
- La variable la plus importante est de loin le **glucose**, suivie de l'IMC.

### Installation et utilisation
```bash
pip install -r requirements.txt

python main.py                       # lance toute l'analyse (~15 s), crée le modèle
python main.py --skip-tuning         # version plus rapide, sans GridSearchCV
python predict.py --glucose 150 --bmi 33.6 --age 50     # prédire pour une patiente
python -m pytest -v                  # lance les 23 tests
jupyter notebook projet_diabete.ipynb
```
Exemple de sortie de `predict.py` :
```
Probabilité de diabète : 71.9%
Seuil de décision      : 0.256
Niveau de risque       : élevé
Prédiction             : DIABÉTIQUE
```
> Le fichier `models/best_model.joblib` dépend de la version de scikit-learn. En cas d'avertissement de version ou d'erreur, relancez `python main.py` pour le recréer.

### Structure du projet
```
projet_diabete/
├── data/diabetes.csv          # données
├── projet_diabete.ipynb       # notebook commenté
├── main.py                    # pipeline complet
├── predict.py                 # prédiction en ligne de commande
├── diabete/                   # code en modules (data, models, balancing, ...)
├── tests/                     # 23 tests automatiques
├── images/                    # 16 graphiques
├── results/                   # tableaux et rapport
└── models/best_model.joblib   # modèle sauvegardé
```

### Bonnes pratiques appliquées
- Pas de fuite de données : imputation, normalisation et rééquilibrage dans un `Pipeline`
- Le jeu de test n'est jamais rééquilibré et n'est utilisé qu'une fois
- Seuil choisi sans le jeu de test
- Plusieurs métriques (recall, precision, F1, balanced accuracy, ROC AUC)
- Code en fonctions, tests automatiques, résultats reproductibles

### Limites
- Petit jeu de données (768 lignes), beaucoup de valeurs manquantes (Insulin, SkinThickness)
- Une seule population (femmes Pima, 21 ans et plus) : pas de généralisation
- Beaucoup de fausses alertes avec le seuil choisi
- **Outil pédagogique : il ne remplace pas un diagnostic médical.**

### Auteur
**Votre Nom** : [GitHub](https://github.com/VOTRE_NOM) • [LinkedIn](https://www.linkedin.com/in/VOTRE_PROFIL)

---

## 🇬🇧 English

### Overview
A data science project that estimates the risk that a patient is **diabetic** from simple medical measurements (glucose, BMI, age, family history...). It is a **binary classification** problem with **imbalanced classes** (65% / 35%), designed as an **early screening** tool.

- **Data**: Pima Indians Diabetes (768 patients, 8 features + target `Outcome`)
- **Language**: Python 3.9+
- **Libraries**: pandas, numpy, matplotlib, seaborn, scikit-learn, imbalanced-learn, joblib, pytest

### What the project does
1. Data quality checks and cleaning (impossible zeros in glucose, blood pressure, insulin, etc. are treated as missing values and filled with the median)
2. Exploratory analysis (histograms, boxplots, correlations)
3. Train / test split (80 / 20, stratified, `random_state=42`)
4. Comparison of 5 models with cross-validation: Logistic Regression, KNN, SVM, Random Forest, Gradient Boosting
5. Class balancing: class weights, random oversampling, SMOTE, random undersampling
6. Simple, explainable model: baseline and a depth-3 decision tree
7. Hyperparameter tuning (`GridSearchCV`)
8. Decision threshold selection (F2-score, out-of-fold probabilities)
9. Final evaluation on the test set and interpretation (feature importance)
10. Model saving (`joblib`) and a prediction script

### Results (test set: 154 patients, 54 diabetic)

| Model | Recall | Precision | F1 | False negatives | False positives |
|---|---|---|---|---|---|
| Baseline (always "no") | 0.000 | 0.000 | 0.000 | 54 | 0 |
| Decision tree (depth 3) | 0.852 | 0.529 | 0.652 | 8 | 41 |
| Logistic Regression, no balancing | 0.500 | 0.600 | 0.545 | 27 | 18 |
| Logistic Regression + class weights | 0.704 | 0.603 | 0.650 | 16 | 25 |
| **Final model (threshold 0.26)** | **0.944** | 0.520 | 0.671 | **3** | 47 |

- The **final model** (Logistic Regression, `C=0.1`, `class_weight="balanced"`, threshold 0.26) detects **51 of 54 diabetic patients**, at the cost of false alarms, which is acceptable for screening because a confirmation test follows.
- The **baseline** reaches 65% accuracy but finds no diabetic patient: accuracy alone is misleading.
- The most important feature by far is **glucose**, followed by BMI.

### Installation and usage
```bash
pip install -r requirements.txt

python main.py                       # runs the full analysis (~15 s), creates the model
python main.py --skip-tuning         # faster, without GridSearchCV
python predict.py --glucose 150 --bmi 33.6 --age 50     # predict for one patient
python -m pytest -v                  # runs the 23 tests
jupyter notebook projet_diabete.ipynb
```
> The saved model depends on the scikit-learn version. If you get a version warning or an error, run `python main.py` again to recreate it.

### Best practices
- No data leakage: imputation, scaling and resampling are inside a `Pipeline`
- The test set is never resampled and is used only once
- The threshold is chosen without the test set
- Several metrics (recall, precision, F1, balanced accuracy, ROC AUC)
- Modular code, automated tests, reproducible results

### Limitations
- Small dataset (768 rows) with many missing values (Insulin, SkinThickness)
- Single population (Pima women, 21 and older): results do not generalize
- Many false alarms at the chosen threshold
- **Educational tool: it does not replace a medical diagnosis.**

### Author
**Your Name**: [GitHub](https://github.com/YOUR_USERNAME) • [LinkedIn](https://www.linkedin.com/in/YOUR_PROFILE)

---

*Data source: Pima Indians Diabetes Database (NIDDK), available on Kaggle and the UCI repository.*
