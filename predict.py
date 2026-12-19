"""Prédire le risque de diabète pour une nouvelle patiente.

Exemples :
    python predict.py --glucose 150 --bmi 33.6 --age 50
    python predict.py --pregnancies 2 --glucose 120 --blood-pressure 70 \
                      --skin-thickness 25 --insulin 80 --bmi 28 --dpf 0.4 --age 35

Les valeurs non renseignées sont remplacées par la médiane du jeu d'entraînement.
Il faut avoir lancé `python main.py` au moins une fois pour créer le modèle.
"""

import argparse
import sys

from diabete.config import MODEL_PATH
from diabete.models import load_model
from diabete.predict import predict_patient


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prédiction du risque de diabète")
    p.add_argument("--pregnancies", type=float, help="nombre de grossesses")
    p.add_argument("--glucose", type=float, help="glucose (mg/dL)")
    p.add_argument("--blood-pressure", type=float, help="tension diastolique (mm Hg)")
    p.add_argument("--skin-thickness", type=float, help="pli cutané du triceps (mm)")
    p.add_argument("--insulin", type=float, help="insuline (mu U/ml)")
    p.add_argument("--bmi", type=float, help="indice de masse corporelle")
    p.add_argument("--dpf", type=float, help="DiabetesPedigreeFunction")
    p.add_argument("--age", type=float, help="âge en années")
    p.add_argument("--model", default=str(MODEL_PATH), help="chemin du modèle .joblib")
    return p.parse_args()


def main() -> int:
    a = parse_args()
    patient = {
        "Pregnancies": a.pregnancies,
        "Glucose": a.glucose,
        "BloodPressure": a.blood_pressure,
        "SkinThickness": a.skin_thickness,
        "Insulin": a.insulin,
        "BMI": a.bmi,
        "DiabetesPedigreeFunction": a.dpf,
        "Age": a.age,
    }
    if all(v is None for v in patient.values()):
        print("Donne au moins une valeur (ex. --glucose 150). Aide : python predict.py -h")
        return 1

    try:
        bundle = load_model(a.model)
        res = predict_patient(bundle, patient)
    except (FileNotFoundError, ValueError) as e:
        print(f"Erreur : {e}")
        return 1

    print(f"Probabilité de diabète : {res['probabilite_diabete']:.1%}")
    print(f"Seuil de décision      : {res['seuil']}")
    print(f"Niveau de risque       : {res['niveau_risque']}")
    print("Prédiction             :", "DIABÉTIQUE" if res["prediction"] else "non diabétique")
    print("\nOutil pédagogique : il ne remplace pas un diagnostic médical.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
