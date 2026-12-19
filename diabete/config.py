"""Paramètres globaux du projet (chemins, colonnes, constantes)."""

from pathlib import Path

# --- Chemins -----------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "diabetes.csv"
IMAGES_DIR = ROOT / "images"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"

# --- Colonnes ----------------------------------------------------------
TARGET = "Outcome"
FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

# Colonnes où un 0 est impossible médicalement : c'est une valeur manquante.
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

# Bornes plausibles pour valider les données saisies pour une prédiction.
PLAUSIBLE_RANGES = {
    "Pregnancies": (0, 20),
    "Glucose": (0, 400),
    "BloodPressure": (0, 250),
    "SkinThickness": (0, 100),
    "Insulin": (0, 1000),
    "BMI": (0, 80),
    "DiabetesPedigreeFunction": (0, 3.5),
    "Age": (1, 120),
}

# --- Paramètres d'apprentissage ---------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
