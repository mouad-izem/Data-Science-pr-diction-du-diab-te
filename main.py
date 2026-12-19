"""
Mini projet Data Science : prédiction du diabète (Pima Indians Diabetes)

Lance toute la chaîne : nettoyage, analyse, comparaison de 5 modèles par
validation croisée, équilibrage des données, modèle simple (arbre de décision),
optimisation des hyperparamètres, réglage du seuil de décision, évaluation sur
le jeu de test, sauvegarde du modèle et du rapport.

Utilisation :
    python main.py                 # analyse complète
    python main.py --skip-tuning   # plus rapide : sans GridSearchCV
"""

import argparse
import logging

import matplotlib

matplotlib.use("Agg")  # sauvegarde des figures sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import pandas as pd

from diabete import visualization as viz
from diabete.balancing import (
    balancing_counts_table,
    cross_validate_balancing,
    evaluate_balancing_on_test,
    get_balancing_pipelines,
    test_metrics,
)
from diabete.config import FEATURES, IMAGES_DIR, MODEL_PATH, RESULTS_DIR
from diabete.data import (
    class_balance,
    data_quality_report,
    load_data,
    replace_invalid_zeros,
    split_data,
)
from diabete.models import (
    PARAM_GRIDS,
    compute_permutation_importance,
    cross_validate_models,
    evaluate_model,
    find_best_threshold,
    get_models,
    get_oof_probabilities,
    save_model,
    threshold_table,
    tune_model,
)
from diabete.report import generate_report
from diabete.simple_models import (
    BASELINE_NAME,
    TREE_NAME,
    get_simple_models,
    tree_depth_curve,
    tree_rules,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("diabete")

N_STEPS = 9


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline complet de prédiction du diabète")
    p.add_argument("--skip-tuning", action="store_true",
                   help="ne pas lancer GridSearchCV (plus rapide)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    IMAGES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Données : chargement, contrôle qualité, nettoyage
    # ------------------------------------------------------------------
    log.info("1/%d Chargement et nettoyage des données", N_STEPS)
    brut = load_data()
    print("\n--- Rapport qualité (avant nettoyage) ---")
    print(data_quality_report(brut), "\n")
    df = replace_invalid_zeros(brut)
    print("--- Répartition de la cible ---")
    print(class_balance(df), "\n")

    # ------------------------------------------------------------------
    # 2. Analyse exploratoire
    # ------------------------------------------------------------------
    log.info("2/%d Analyse exploratoire (graphiques)", N_STEPS)
    figures = [
        viz.plot_class_distribution(df, IMAGES_DIR / "01_repartition_classes.png"),
        viz.plot_histograms(df, IMAGES_DIR / "02_histogrammes.png"),
        viz.plot_boxplots(df, save_path=IMAGES_DIR / "03_boxplots.png"),
        viz.plot_correlation(df, IMAGES_DIR / "04_correlation.png"),
        viz.plot_missing_values(df, IMAGES_DIR / "05_valeurs_manquantes.png"),
    ]
    for f in figures:
        plt.close(f)

    # ------------------------------------------------------------------
    # 3. Découpage train / test
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = split_data(df)
    log.info("3/%d Train : %s | Test : %s", N_STEPS, X_train.shape, X_test.shape)

    # ------------------------------------------------------------------
    # 4. Comparaison de 5 modèles par validation croisée
    # ------------------------------------------------------------------
    log.info("4/%d Validation croisée de 5 modèles", N_STEPS)
    modeles = get_models()
    cv_results = cross_validate_models(modeles, X_train, y_train)
    print("\n--- Validation croisée 5 plis (train) ---")
    print(cv_results.round(3), "\n")
    plt.close(viz.plot_model_comparison(cv_results, IMAGES_DIR / "06_comparaison_modeles.png"))
    cv_results.round(4).to_csv(RESULTS_DIR / "comparaison_cv.csv")

    best_name = cv_results.index[0]
    log.info("Meilleur modèle (ROC AUC CV) : %s", best_name)

    # ------------------------------------------------------------------
    # 5. Équilibrage des données (5 stratégies, Régression Logistique)
    # ------------------------------------------------------------------
    log.info("5/%d Équilibrage des classes", N_STEPS)
    comptes = balancing_counts_table(X_train, y_train)
    print("\n--- Effectifs du train avant / après rééquilibrage ---")
    print(comptes.to_string(), "\n")
    plt.close(viz.plot_balancing_effect(comptes, IMAGES_DIR / "12_equilibrage_effectifs.png"))
    comptes.to_csv(RESULTS_DIR / "equilibrage_effectifs.csv")

    pipes_bal = get_balancing_pipelines()
    bal_cv = cross_validate_balancing(pipes_bal, X_train, y_train)
    print("--- Équilibrage : validation croisée 5 plis (train) ---")
    print(bal_cv[["recall_moy", "precision_moy", "f1_moy",
                  "balanced_accuracy_moy", "roc_auc_moy"]].round(3).to_string(), "\n")
    bal_cv.round(4).to_csv(RESULTS_DIR / "equilibrage_cv.csv")

    bal_test = evaluate_balancing_on_test(pipes_bal, X_train, y_train, X_test, y_test)
    print("--- Équilibrage : jeu de test (seuil 0.5) ---")
    print(bal_test.round(3).to_string(), "\n")
    bal_test.round(4).to_csv(RESULTS_DIR / "equilibrage_test.csv")

    cols_graph = ["recall", "precision", "f1", "balanced_accuracy"]
    bal_cv_plot = bal_cv[[f"{c}_moy" for c in cols_graph]].copy()
    bal_cv_plot.columns = cols_graph
    plt.close(viz.plot_balancing_comparison(
        bal_cv_plot, IMAGES_DIR / "13_equilibrage_comparaison.png"))

    # ------------------------------------------------------------------
    # 6. Modèle simple : baseline + arbre de décision de profondeur 3
    # ------------------------------------------------------------------
    log.info("6/%d Modèle simple (arbre de décision)", N_STEPS)
    simples = get_simple_models()
    for pipe in simples.values():
        pipe.fit(X_train, y_train)
    regles = tree_rules(simples[TREE_NAME], X_train.columns)
    print("\n--- Règles de l'arbre de décision ---")
    print(regles)
    (RESULTS_DIR / "arbre_regles.txt").write_text(regles, encoding="utf-8")
    plt.close(viz.plot_decision_tree(
        simples[TREE_NAME], X_train.columns, IMAGES_DIR / "14_arbre_decision.png"))

    courbe = tree_depth_curve(X_train, y_train)
    print("--- ROC AUC de l'arbre selon la profondeur ---")
    print(courbe.round(3).to_string(), "\n")
    courbe.round(4).to_csv(RESULTS_DIR / "profondeur_arbre.csv")
    plt.close(viz.plot_tree_depth_curve(courbe, 3, IMAGES_DIR / "15_profondeur_arbre.png"))

    # ------------------------------------------------------------------
    # 7. Optimisation des hyperparamètres du meilleur modèle
    # ------------------------------------------------------------------
    if args.skip_tuning:
        log.info("7/%d Optimisation ignorée (--skip-tuning)", N_STEPS)
        best_pipe = modeles[best_name].fit(X_train, y_train)
        best_params, best_cv = {}, float(cv_results.loc[best_name, "roc_auc_moy"])
    else:
        log.info("7/%d GridSearchCV sur %s", N_STEPS, best_name)
        grille = tune_model(modeles[best_name], PARAM_GRIDS[best_name], X_train, y_train)
        best_pipe, best_params, best_cv = grille.best_estimator_, grille.best_params_, grille.best_score_
        print(f"\nMeilleurs paramètres : {best_params}")
        print(f"ROC AUC (CV) : {best_cv:.3f}\n")

    # ------------------------------------------------------------------
    # 8. Choix du seuil de décision (sur le train, probabilités out-of-fold)
    # ------------------------------------------------------------------
    log.info("8/%d Réglage du seuil de décision (F2-score)", N_STEPS)
    proba_oof = get_oof_probabilities(best_pipe, X_train, y_train)
    seuil, f2 = find_best_threshold(y_train, proba_oof, beta=2.0)
    print(f"Seuil optimal : {seuil:.3f} (F2 = {f2:.3f})\n")
    plt.close(viz.plot_threshold_curve(
        threshold_table(y_train, proba_oof), seuil, IMAGES_DIR / "07_seuil_decision.png"))

    # ------------------------------------------------------------------
    # 9. Évaluation finale sur le jeu de test (jamais utilisé avant)
    # ------------------------------------------------------------------
    log.info("9/%d Évaluation finale sur le test", N_STEPS)
    m_def = evaluate_model(best_pipe, X_test, y_test, threshold=0.5)
    m_opt = evaluate_model(best_pipe, X_test, y_test, threshold=seuil)
    comparaison = pd.DataFrame({"seuil 0.5": m_def, "seuil optimisé": m_opt}).T
    cols_comptes = ["vrais_negatifs", "faux_positifs", "faux_negatifs", "vrais_positifs"]
    comparaison[cols_comptes] = comparaison[cols_comptes].astype(int)
    print("--- Résultats sur le jeu de test ---")
    print(comparaison.round(3).to_string(), "\n")
    comparaison.round(4).to_csv(RESULTS_DIR / "metriques_test.csv")

    # Synthèse : modèles simples, équilibrage et modèle final côte à côte
    lignes = {
        BASELINE_NAME: test_metrics(simples[BASELINE_NAME], X_test, y_test),
        TREE_NAME: test_metrics(simples[TREE_NAME], X_test, y_test),
        "Rég. Logistique sans équilibrage": bal_test.loc["Sans équilibrage"].to_dict(),
        "Rég. Logistique + poids de classes": bal_test.loc["Poids de classes"].to_dict(),
        "Rég. Logistique + SMOTE": bal_test.loc["SMOTE"].to_dict(),
        f"Modèle final (seuil {seuil:.2f})": test_metrics(best_pipe, X_test, y_test, seuil),
    }
    synthese = pd.DataFrame(lignes).T
    synthese[["faux_negatifs", "faux_positifs"]] = synthese[
        ["faux_negatifs", "faux_positifs"]].astype(int)
    synthese.index.name = "Modèle"
    print("--- Synthèse sur le jeu de test ---")
    print(synthese.round(3).to_string(), "\n")
    synthese.round(4).to_csv(RESULTS_DIR / "synthese_finale.csv")
    plt.close(viz.plot_final_summary(synthese, IMAGES_DIR / "16_synthese_finale.png"))

    # Courbes ROC / PR : tous les modèles + le modèle optimisé
    ajustes = {nom: p.fit(X_train, y_train) for nom, p in modeles.items()}
    ajustes[TREE_NAME] = simples[TREE_NAME]
    ajustes[f"{best_name} (optimisé)"] = best_pipe
    plt.close(viz.plot_roc_curves(ajustes, X_test, y_test, IMAGES_DIR / "08_courbes_roc.png"))
    plt.close(viz.plot_precision_recall(ajustes, X_test, y_test, IMAGES_DIR / "09_precision_recall.png"))

    n1, n2 = f"{best_name}\nseuil 0.50", f"{best_name}\nseuil optimisé {seuil:.2f}"
    plt.close(viz.plot_confusion_matrices(
        {n1: best_pipe, n2: best_pipe}, X_test, y_test,
        thresholds={n1: 0.5, n2: seuil},
        save_path=IMAGES_DIR / "10_matrices_confusion.png"))

    importances = compute_permutation_importance(best_pipe, X_test, y_test)
    plt.close(viz.plot_feature_importance(importances, IMAGES_DIR / "11_importance_variables.png"))
    print("--- Importance des variables ---")
    print(importances.round(4), "\n")

    # ------------------------------------------------------------------
    # Sauvegarde : modèle + rapport
    # ------------------------------------------------------------------
    save_model(best_pipe, seuil, FEATURES, MODEL_PATH, metrics=m_opt)
    rapport = generate_report(
        RESULTS_DIR / "rapport.md", cv_results, best_name, best_params,
        best_cv, m_def, m_opt, importances,
        balancing_counts=comptes, balancing_cv=bal_cv, balancing_test=bal_test,
        tree_rules_text=regles, final_summary=synthese,
    )
    log.info("Modèle sauvegardé : %s", MODEL_PATH)
    log.info("Rapport : %s", rapport)
    log.info("Graphiques : %s", IMAGES_DIR)
    print("\nEssaie une prédiction :  python predict.py --glucose 150 --bmi 33.6 --age 50")


if __name__ == "__main__":
    main()
