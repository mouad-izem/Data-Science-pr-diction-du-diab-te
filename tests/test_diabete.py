"""Tests automatiques. Lancer :  python -m pytest -v"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diabete.config import FEATURES, TARGET, ZERO_AS_MISSING
from diabete.data import (
    class_balance,
    data_quality_report,
    load_data,
    replace_invalid_zeros,
    split_data,
)
from diabete.models import (
    build_pipeline,
    evaluate_model,
    find_best_threshold,
    get_models,
    load_model,
    save_model,
)
from diabete.predict import predict_patient, risk_level, validate_patient


@pytest.fixture(scope="module")
def df():
    return load_data()


# ---------------------------- données ----------------------------------
def test_load_data_shape(df):
    assert df.shape == (768, 9)
    assert set(FEATURES + [TARGET]) == set(df.columns)


def test_load_data_missing_file():
    with pytest.raises(FileNotFoundError):
        load_data("fichier_inexistant.csv")


def test_replace_invalid_zeros(df):
    propre = replace_invalid_zeros(df)
    assert (propre[ZERO_AS_MISSING] == 0).sum().sum() == 0
    assert propre[ZERO_AS_MISSING].isna().sum().sum() > 0
    # l'original n'est pas modifié
    assert (df[ZERO_AS_MISSING] == 0).sum().sum() > 0
    # Pregnancies peut légitimement valoir 0
    assert (propre["Pregnancies"] == 0).any()


def test_quality_report_and_balance(df):
    rapport = data_quality_report(df)
    assert list(rapport.index) == list(df.columns)
    equilibre = class_balance(df)
    assert equilibre["effectif"].sum() == 768
    assert equilibre["proportion"].sum() == pytest.approx(1.0, abs=0.01)


def test_split_is_stratified(df):
    X_train, X_test, y_train, y_test = split_data(replace_invalid_zeros(df))
    assert len(X_train) + len(X_test) == 768
    assert len(X_test) == pytest.approx(768 * 0.2, abs=1)
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.02)


# ---------------------------- modèles ----------------------------------
def test_pipeline_handles_nan(df):
    propre = replace_invalid_zeros(df)
    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(propre[FEATURES], propre[TARGET])
    proba = pipe.predict_proba(propre[FEATURES])[:, 1]
    assert not np.isnan(proba).any()
    assert ((proba >= 0) & (proba <= 1)).all()


def test_get_models_returns_five():
    modeles = get_models()
    assert len(modeles) == 5
    assert all(hasattr(p, "predict_proba") for p in modeles.values())


def test_find_best_threshold_range():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    proba = np.clip(y * 0.4 + rng.random(200) * 0.6, 0, 1)
    seuil, score = find_best_threshold(y, proba)
    assert 0 <= seuil <= 1
    assert 0 <= score <= 1


def test_evaluate_model_keys_and_consistency(df):
    propre = replace_invalid_zeros(df)
    X_train, X_test, y_train, y_test = split_data(propre)
    pipe = build_pipeline(LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    m = evaluate_model(pipe, X_test, y_test, threshold=0.5)
    total = m["vrais_negatifs"] + m["faux_positifs"] + m["faux_negatifs"] + m["vrais_positifs"]
    assert total == len(y_test)
    assert 0.6 < m["accuracy"] < 1
    assert m["roc_auc"] > 0.7


def test_lower_threshold_increases_recall(df):
    propre = replace_invalid_zeros(df)
    X_train, X_test, y_train, y_test = split_data(propre)
    pipe = build_pipeline(LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    assert (evaluate_model(pipe, X_test, y_test, 0.3)["recall"]
            >= evaluate_model(pipe, X_test, y_test, 0.7)["recall"])


def test_save_and_load_model(df, tmp_path):
    propre = replace_invalid_zeros(df)
    pipe = build_pipeline(LogisticRegression(max_iter=1000)).fit(
        propre[FEATURES], propre[TARGET])
    chemin = save_model(pipe, 0.35, FEATURES, tmp_path / "m.joblib")
    bundle = load_model(chemin)
    assert bundle["threshold"] == 0.35
    assert bundle["features"] == FEATURES


def test_load_model_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "absent.joblib")


# ---------------------------- prédiction -------------------------------
@pytest.fixture(scope="module")
def bundle(df):
    propre = replace_invalid_zeros(df)
    pipe = build_pipeline(LogisticRegression(max_iter=1000)).fit(
        propre[FEATURES], propre[TARGET])
    return {"pipeline": pipe, "threshold": 0.4, "features": FEATURES}


def test_predict_patient_output(bundle):
    res = predict_patient(bundle, {"Glucose": 180, "BMI": 38, "Age": 55})
    assert set(res) == {"probabilite_diabete", "seuil", "prediction", "niveau_risque"}
    assert 0 <= res["probabilite_diabete"] <= 1
    assert res["prediction"] in (0, 1)


def test_high_risk_greater_than_low_risk(bundle):
    haut = predict_patient(bundle, {"Glucose": 190, "BMI": 40, "Age": 60, "Pregnancies": 6})
    bas = predict_patient(bundle, {"Glucose": 85, "BMI": 22, "Age": 23, "Pregnancies": 0})
    assert haut["probabilite_diabete"] > bas["probabilite_diabete"]


def test_validate_patient_errors():
    with pytest.raises(ValueError):
        validate_patient({"Glucose": 9999})
    with pytest.raises(ValueError):
        validate_patient({"Poids": 70})
    ok = validate_patient({"Glucose": 120})
    assert ok["Glucose"] == 120.0 and np.isnan(ok["Age"])


def test_risk_level():
    assert risk_level(0.9, 0.4) == "élevé"
    assert risk_level(0.25, 0.4) == "modéré"
    assert risk_level(0.05, 0.4) == "faible"


# ---------------------------- équilibrage ------------------------------
from diabete.balancing import (  # noqa: E402
    STRATEGY_NAMES,
    balancing_counts_table,
    build_balanced_pipeline,
    evaluate_balancing_on_test,
    get_balancing_pipelines,
    make_sampler,
    test_metrics as compute_test_metrics,
)
from diabete.simple_models import (  # noqa: E402
    BASELINE_NAME,
    TREE_NAME,
    get_simple_models,
    tree_depth_curve,
    tree_rules,
)


@pytest.fixture(scope="module")
def split(df):
    return split_data(replace_invalid_zeros(df))


def test_five_balancing_strategies():
    pipes = get_balancing_pipelines()
    assert list(pipes) == STRATEGY_NAMES
    assert len(pipes) == 5


def test_counts_table_is_balanced_after_resampling(split):
    X_train, _, y_train, _ = split
    t = balancing_counts_table(X_train, y_train)
    # sans équilibrage : on garde la répartition d'origine (environ 35 %)
    assert t.loc["Sans équilibrage", "Diabétiques"] == int(y_train.sum())
    assert t.loc["Sans équilibrage", "% diabétiques"] < 40
    # après rééquilibrage : 50 / 50
    for nom in ["Sur-échantillonnage aléatoire", "SMOTE", "Sous-échantillonnage aléatoire"]:
        assert t.loc[nom, "Diabétiques"] == t.loc[nom, "Non diabétiques"]
    # le sous-échantillonnage réduit le train, les deux autres l'agrandissent
    assert t.loc["Sous-échantillonnage aléatoire", "Total"] < t.loc["Sans équilibrage", "Total"]
    assert t.loc["SMOTE", "Total"] > t.loc["Sans équilibrage", "Total"]


def test_resampling_does_not_touch_test_set(split):
    X_train, X_test, y_train, y_test = split
    n_test = len(X_test)
    pipe = build_balanced_pipeline(LogisticRegression(max_iter=1000), make_sampler("SMOTE"))
    pipe.fit(X_train, y_train)
    # le test (avec ses NaN) est prédit tel quel : même nombre de lignes, aucune ligne ajoutée
    proba = pipe.predict_proba(X_test)[:, 1]
    assert len(proba) == n_test
    assert not np.isnan(proba).any()
    assert y_test.mean() == pytest.approx(0.35, abs=0.03)


def test_balancing_improves_recall_over_no_balancing(split):
    X_train, X_test, y_train, y_test = split
    res = evaluate_balancing_on_test(get_balancing_pipelines(), X_train, y_train, X_test, y_test)
    assert res.loc["Poids de classes", "recall"] > res.loc["Sans équilibrage", "recall"]
    assert res.loc["Sous-échantillonnage aléatoire", "recall"] > res.loc["Sans équilibrage", "recall"]
    assert set(["recall", "precision", "f1", "balanced_accuracy"]) <= set(res.columns)


# ---------------------------- modèles simples --------------------------
def test_baseline_predicts_only_majority_class(split):
    X_train, X_test, y_train, y_test = split
    base = get_simple_models()[BASELINE_NAME].fit(X_train, y_train)
    assert (base.predict(X_test) == 0).all()
    m = compute_test_metrics(base, X_test, y_test)
    assert m["recall"] == 0
    assert m["accuracy"] == pytest.approx(1 - y_test.mean(), abs=0.01)
    assert m["balanced_accuracy"] == pytest.approx(0.5)


def test_simple_tree_is_shallow_and_readable(split):
    X_train, X_test, y_train, y_test = split
    arbre = get_simple_models()[TREE_NAME].fit(X_train, y_train)
    assert arbre.named_steps["model"].get_depth() <= 3
    regles = tree_rules(arbre, X_train.columns)
    assert "Glucose" in regles and "class" in regles
    assert compute_test_metrics(arbre, X_test, y_test)["recall"] > 0.5


def test_tree_depth_curve_shows_overfitting(split):
    X_train, _, y_train, _ = split
    courbe = tree_depth_curve(X_train, y_train, depths=[1, 3, 8])
    assert list(courbe.index) == [1, 3, 8]
    # l'arbre profond colle de plus en plus au train...
    assert courbe.loc[8, "roc_auc_train"] > courbe.loc[3, "roc_auc_train"]
    # ...sans mieux généraliser que l'arbre simple
    assert courbe.loc[8, "roc_auc_validation"] <= courbe.loc[3, "roc_auc_validation"] + 0.02
