"""Prédiction pour une nouvelle patiente à partir du modèle sauvegardé."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FEATURES, PLAUSIBLE_RANGES, ZERO_AS_MISSING


def validate_patient(patient: dict) -> dict:
    """Vérifie que les valeurs saisies sont plausibles.

    Les valeurs absentes ou None sont acceptées (le modèle les remplace par la
    médiane). Lève ValueError pour une clé inconnue ou une valeur hors bornes."""
    inconnues = [k for k in patient if k not in FEATURES]
    if inconnues:
        raise ValueError(f"Variables inconnues : {inconnues}. Attendues : {FEATURES}")

    propre = {}
    for nom in FEATURES:
        valeur = patient.get(nom)
        if valeur is None or (isinstance(valeur, float) and np.isnan(valeur)):
            propre[nom] = np.nan
            continue
        mini, maxi = PLAUSIBLE_RANGES[nom]
        if not mini <= valeur <= maxi:
            raise ValueError(f"{nom}={valeur} hors de la plage plausible [{mini}, {maxi}]")
        propre[nom] = float(valeur)
    return propre


def risk_level(proba: float, threshold: float) -> str:
    """Niveau de risque lisible à partir de la probabilité et du seuil."""
    if proba >= threshold:
        return "élevé"
    if proba >= threshold / 2:
        return "modéré"
    return "faible"


def predict_patient(bundle: dict, patient: dict) -> dict:
    """Prédit le risque de diabète pour une patiente.

    bundle  : dictionnaire retourné par models.load_model()
    patient : ex. {"Glucose": 150, "BMI": 33.6, "Age": 50}
    """
    valeurs = validate_patient(patient)
    ligne = pd.DataFrame([valeurs], columns=FEATURES)
    # même règle de nettoyage que pour l'entraînement : 0 impossible -> manquant
    ligne[ZERO_AS_MISSING] = ligne[ZERO_AS_MISSING].replace(0, np.nan)

    proba = float(bundle["pipeline"].predict_proba(ligne)[0, 1])
    seuil = float(bundle["threshold"])
    return {
        "probabilite_diabete": round(proba, 3),
        "seuil": round(seuil, 3),
        "prediction": int(proba >= seuil),
        "niveau_risque": risk_level(proba, seuil),
    }
