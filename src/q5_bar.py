"""Questions 5 et 6 : classification KNN et classement par événement.

Exécution depuis la racine : python src/q5_bar.py
Les CSV du groupe ne sont jamais modifiés.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from nettoyage import charger_evenements

RACINE = Path(__file__).resolve().parent.parent
NUMERIQUES = ["prix_paye_eur", "achat_jours_avant", "capacite"]
CATEGORIELLES = ["zone", "deja_venu", "genre"]
VARIABLES = NUMERIQUES + CATEGORIELLES
K_TESTES = [1, 3, 5, 7, 11, 15, 21, 31, 51]
GRAINE = 42


def charger_et_verifier():
    """Dédoublonne et contrôle les identifiants avant la jointure."""
    billets_bruts = pd.read_csv(RACINE / "data" / "Dome_billets.csv", encoding="utf-8")
    billets = billets_bruts.drop_duplicates().copy()
    if billets["billet_id"].isna().any() or billets["billet_id"].duplicated().any():
        raise ValueError("Identifiants de billets manquants ou doublons non identiques")
    # Le chargeur commun utilise des chemins relatifs à la racine du dépôt.
    evenements = charger_evenements(verbose=False)
    if (
        evenements["evenement_id"].isna().any()
        or evenements["evenement_id"].duplicated().any()
    ):
        raise ValueError(
            "Identifiants événements manquants ou non uniques après nettoyage"
        )
    fusion = billets.merge(
        evenements,
        on="evenement_id",
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    if len(fusion) != len(billets) or (fusion["_merge"] != "both").any():
        raise ValueError("Jointure incomplète ou multiplication des billets")
    if fusion[VARIABLES].isna().any().any():
        raise ValueError("Variable explicative manquante : examiner avant de continuer")
    for colonne in NUMERIQUES:
        if (
            not pd.api.types.is_numeric_dtype(fusion[colonne])
            or not np.isfinite(fusion[colonne]).all()
        ):
            raise ValueError(f"Variable numérique invalide : {colonne}")
    for colonne in CATEGORIELLES:
        if (
            not fusion[colonne]
            .map(lambda valeur: isinstance(valeur, str) and bool(valeur.strip()))
            .all()
        ):
            raise ValueError(f"Catégorie vide ou non textuelle : {colonne}")
    if (fusion["conso_bar_eur"].dropna() < 0).any():
        raise ValueError("Consommation négative : examiner avant de définir la cible")
    if (
        (fusion["prix_paye_eur"] < 0).any()
        or (fusion["achat_jours_avant"] < 0).any()
        or (fusion["capacite"] <= 0).any()
    ):
        raise ValueError("Valeur impossible dans les variables du modèle")
    audit = {
        "billets_bruts": len(billets_bruts),
        "doublons_exacts": int(billets_bruts.duplicated().sum()),
        "billets_distincts": len(billets),
        "evenements_distincts": len(evenements),
        "billets_apres_jointure": len(fusion),
        "evenements_representes": int(fusion.evenement_id.nunique()),
        "conso_positive": int((fusion.conso_bar_eur > 0).sum()),
        "conso_nulle": int((fusion.conso_bar_eur == 0).sum()),
        "conso_inconnue": int(fusion.conso_bar_eur.isna().sum()),
        "prix_nuls": int((fusion.prix_paye_eur == 0).sum()),
        "max_billets_par_evenement": int(fusion.groupby("evenement_id").size().max()),
    }
    return fusion.drop(columns="_merge"), audit


def creer_modele(k):
    """Standardise les nombres et encode les catégories dans chaque apprentissage."""
    preparation = ColumnTransformer(
        [
            ("nombres", StandardScaler(), NUMERIQUES),
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIELLES),
        ]
    )
    return make_pipeline(preparation, KNeighborsClassifier(n_neighbors=k))


def evaluer_classes(y_test, predictions):
    """Calcule les métriques pour les deux classes du test."""
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "accuracy_equilibree": balanced_accuracy_score(y_test, predictions),
        "precision_consommateur": precision_score(
            y_test, predictions, pos_label=1, zero_division=0
        )
        if tp + fp
        else None,
        "rappel_consommateur": recall_score(y_test, predictions, pos_label=1),
        "precision_non_consommateur": precision_score(
            y_test, predictions, pos_label=0, zero_division=0
        )
        if tn + fn
        else None,
        "rappel_non_consommateur": recall_score(y_test, predictions, pos_label=0),
        "vrais_negatifs": int(tn),
        "faux_positifs": int(fp),
        "faux_negatifs": int(fn),
        "vrais_positifs": int(tp),
    }


def preparer_jeux(data):
    """Sépare les événements et exclut les consommations inconnues."""
    etiquetes = data.loc[data["conso_bar_eur"].notna()].copy()
    etiquetes["cible"] = (etiquetes["conso_bar_eur"] > 0).astype(int)
    evenements = sorted(etiquetes["evenement_id"].unique())
    ev_train, ev_test = train_test_split(evenements, test_size=0.2, random_state=GRAINE)
    train = etiquetes[etiquetes.evenement_id.isin(ev_train)].copy()
    test = etiquetes[etiquetes.evenement_id.isin(ev_test)].copy()
    if not set(train.evenement_id).isdisjoint(test.evenement_id):
        raise ValueError("Un événement figure dans les deux jeux")
    if set(train.cible) != {0, 1} or set(test.cible) != {0, 1}:
        raise ValueError("Les deux classes doivent figurer dans chaque jeu")
    return etiquetes, train, test


def choisir_k(train):
    """Choisit k exclusivement par validation croisée sur les événements d'entraînement."""
    x, y = train[VARIABLES], train.cible
    plis = list(GroupKFold(n_splits=5).split(x, y, groups=train.evenement_id))
    for apprentissage, validation in plis:
        if set(y.iloc[apprentissage]) != {0, 1} or set(y.iloc[validation]) != {0, 1}:
            raise ValueError("Chaque pli doit contenir les deux classes")
        if max(K_TESTES) > len(apprentissage):
            raise ValueError("Un k dépasse la taille du plus petit apprentissage")
    lignes = []
    for k in K_TESTES:
        scores = cross_val_score(
            creer_modele(k),
            x,
            y,
            cv=plis,
            scoring="balanced_accuracy",
            error_score="raise",
        )
        lignes.append(
            {
                "k": k,
                "accuracy_equilibree_cv_moyenne": scores.mean(),
                "ecart_type_cv": scores.std(),
            }
        )
    comparaison = pd.DataFrame(lignes).sort_values(
        ["accuracy_equilibree_cv_moyenne", "k"], ascending=[False, True]
    )
    return int(comparaison.iloc[0]["k"]), comparaison


def main():
    data, audit = charger_et_verifier()
    _, train, test = preparer_jeux(data)
    k, comparaison = choisir_k(train)
    modele = creer_modele(k).fit(train[VARIABLES], train.cible)
    naif = DummyClassifier(strategy="most_frequent").fit(train[VARIABLES], train.cible)
    predictions = modele.predict(test[VARIABLES])
    scores = modele.predict_proba(test[VARIABLES])[:, list(modele.classes_).index(1)]
    bilan = {
        "audit": audit,
        "train_billets": len(train),
        "test_billets": len(test),
        "train_evenements": int(train.evenement_id.nunique()),
        "test_evenements": int(test.evenement_id.nunique()),
        "train_positifs": int(train.cible.sum()),
        "test_positifs": int(test.cible.sum()),
        "variables": VARIABLES,
        "k": k,
        "knn_test": evaluer_classes(test.cible, predictions),
        "majoritaire_test": evaluer_classes(test.cible, naif.predict(test[VARIABLES])),
    }
    sortie = RACINE / "resultats"
    sortie.mkdir(exist_ok=True)
    figures = RACINE / "figures"
    figures.mkdir(exist_ok=True)
    comparaison.to_csv(
        sortie / "q5_comparaison_k.csv", index=False, encoding="utf-8-sig"
    )
    verification = test[["billet_id", "evenement_id", "cible"]].copy()
    verification["prediction"] = predictions
    verification["score_conso"] = scores
    verification.to_csv(
        sortie / "q5_predictions_test.csv", index=False, encoding="utf-8-sig"
    )
    (sortie / "q5_indicateurs.json").write_text(
        json.dumps(bilan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    graphique = comparaison.sort_values("k")
    plt.figure(figsize=(7, 4))
    plt.errorbar(
        graphique.k,
        graphique.accuracy_equilibree_cv_moyenne,
        yerr=graphique.ecart_type_cv,
        marker="o",
        capsize=3,
    )
    plt.axhline(0.5, color="gray", linestyle="--", label="Classe majoritaire : 0,50")
    plt.xlabel("Nombre de voisins k")
    plt.ylabel("Accuracy équilibrée en validation croisée")
    plt.title("Choix de k sur les événements d’entraînement")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures / "q5_choix_k.png", dpi=150)
    plt.close()
    print(json.dumps(bilan, ensure_ascii=False, indent=2))
    return bilan


if __name__ == "__main__":
    main()
