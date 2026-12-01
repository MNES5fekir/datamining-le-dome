"""Comparaison exploratoire de variables, sur les événements d'entraînement uniquement.

Exécution depuis la racine : python src/diagnostic_q5.py
Les variantes avec âge et notoriété supposent leur disponibilité à l'achat ;
elles ne remplacent pas le modèle principal.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from q5_bar import (
    CATEGORIELLES,
    GRAINE,
    NUMERIQUES,
    RACINE,
    charger_et_verifier,
    creer_modele,
)

# Les variantes sont fixées avant comparaison. Leur résultat ne doit pas servir
# à réutiliser le test déjà observé comme nouveau test indépendant.
VARIANTES = {
    "reference": (NUMERIQUES, CATEGORIELLES),
    "reference_sans_standardisation": (NUMERIQUES, CATEGORIELLES),
    "sans_genre": (NUMERIQUES, ["zone", "deja_venu"]),
    "sans_variables_evenement": (
        ["prix_paye_eur", "achat_jours_avant"],
        ["zone", "deja_venu"],
    ),
    "avec_notoriete_hypothese": (NUMERIQUES + ["notoriete_artiste"], CATEGORIELLES),
    "avec_age_hypothese": (NUMERIQUES + ["age"], CATEGORIELLES),
    "avec_age_et_notoriete_hypothese": (
        NUMERIQUES + ["age", "notoriete_artiste"],
        CATEGORIELLES,
    ),
}
K = 5


def donnees_entrainement():
    """Reproduit le découpage principal sans exploiter les lignes de test."""
    data, _ = charger_et_verifier()
    data = data[data.conso_bar_eur.notna()].copy()
    evenements = sorted(data.evenement_id.unique())
    evenements_train, _ = train_test_split(
        evenements, test_size=0.2, random_state=GRAINE
    )
    train = data[data.evenement_id.isin(evenements_train)].copy()
    train["cible"] = (train.conso_bar_eur > 0).astype(int)
    return train


def modele_variante(nombres, categories, standardiser=True):
    """Impute les valeurs numériques par la médiane apprise dans chaque pli."""
    numerique = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler() if standardiser else "passthrough",
    )
    preparation = ColumnTransformer(
        [
            ("nombres", numerique, nombres),
            ("categories", OneHotEncoder(handle_unknown="ignore"), categories),
        ]
    )
    return make_pipeline(preparation, KNeighborsClassifier(n_neighbors=K))


def comparer_variables(train, plis):
    """Compare les variantes sur les mêmes plis et le même k."""
    lignes = []
    for nom, (nombres, categories) in VARIANTES.items():
        scores, rappels_zero, rappels_un = [], [], []
        for indices_fit, indices_validation in plis:
            apprentissage = train.iloc[indices_fit]
            validation = train.iloc[indices_validation]
            modele = modele_variante(
                nombres,
                categories,
                standardiser=(nom != "reference_sans_standardisation"),
            )
            modele.fit(apprentissage[nombres + categories], apprentissage.cible)
            prediction = modele.predict(validation[nombres + categories])
            scores.append(balanced_accuracy_score(validation.cible, prediction))
            rappels_zero.append(recall_score(validation.cible, prediction, pos_label=0))
            rappels_un.append(recall_score(validation.cible, prediction, pos_label=1))
        lignes.append(
            {
                "variante": nom,
                "accuracy_equilibree_moyenne": np.mean(scores),
                "accuracy_equilibree_ecart_type": np.std(scores),
                "rappel_non_consommateur_moyen": np.mean(rappels_zero),
                "rappel_consommateur_moyen": np.mean(rappels_un),
                "scores_plis": ";".join(f"{score:.6f}" for score in scores),
            }
        )
    return pd.DataFrame(lignes)


def diagnostiquer_voisins(train, plis):
    """Décompose les distances aux cinq voisins, hors pli de validation."""
    sommes = {nom: 0.0 for nom in NUMERIQUES + CATEGORIELLES}
    total_paires = 0
    distance_cinquieme = []
    for indices_fit, indices_validation in plis:
        apprentissage = train.iloc[indices_fit]
        validation = train.iloc[indices_validation]
        modele = creer_modele(K).fit(apprentissage, apprentissage.cible)
        preparation = modele[0]
        reference = preparation.transform(apprentissage)
        requetes = preparation.transform(validation)
        distances, indices = modele[1].kneighbors(requetes)
        reference = (
            reference.toarray()
            if hasattr(reference, "toarray")
            else np.asarray(reference)
        )
        requetes = (
            requetes.toarray() if hasattr(requetes, "toarray") else np.asarray(requetes)
        )
        difference = (reference[indices] - requetes[:, None, :]) ** 2
        for i, nom in enumerate(NUMERIQUES):
            sommes[nom] += float(difference[:, :, i].sum())
        position = len(NUMERIQUES)
        encodeur = preparation.named_transformers_["categories"]
        for nom, modalites in zip(CATEGORIELLES, encodeur.categories_):
            fin = position + len(modalites)
            sommes[nom] += float(difference[:, :, position:fin].sum())
            position = fin
        total_paires += difference.shape[0] * difference.shape[1]
        distance_cinquieme.extend(distances[:, -1].tolist())
    somme_totale = sum(sommes.values())
    return {
        "nombre_de_paires_voisins": total_paires,
        "distance_au_5e_voisin_mediane": float(np.median(distance_cinquieme)),
        "part_distance_carree_par_variable": {
            nom: valeur / somme_totale for nom, valeur in sommes.items()
        },
    }


def main():
    train = donnees_entrainement()
    plis = list(GroupKFold(n_splits=5).split(train, train.cible, train.evenement_id))
    comparaison = comparer_variables(train, plis)
    details = {
        "billets_entrainement": len(train),
        "consommateurs_entrainement": int(train.cible.sum()),
        "non_consommateurs_entrainement": int((train.cible == 0).sum()),
        "ages_manquants_entrainement": int(train.age.isna().sum()),
        "notorietes_manquantes_entrainement": int(train.notoriete_artiste.isna().sum()),
        "ages_12_entrainement": int((train.age == 12).sum()),
        "diagnostic_distances": diagnostiquer_voisins(train, plis),
    }
    sortie = Path(RACINE) / "resultats"
    sortie.mkdir(exist_ok=True)
    comparaison.to_csv(
        sortie / "q5_diagnostic_variables_cv.csv", index=False, encoding="utf-8-sig"
    )
    (sortie / "q5_diagnostic_entrainement.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(comparaison.to_string(index=False))
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
