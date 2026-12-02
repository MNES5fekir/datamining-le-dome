"""Question 6 : classement pédagogique des billets par événement."""

import json

import numpy as np

from q5_bar import (
    RACINE,
    VARIABLES,
    charger_et_verifier,
    choisir_k,
    creer_modele,
    preparer_jeux,
)


def classer(data, scores, limite):
    """Classe au sein de chaque événement ; billet_id départage les égalités."""
    scores = np.asarray(scores)
    if not isinstance(limite, int) or isinstance(limite, bool) or limite < 0:
        raise ValueError("Le quota doit être un entier positif ou nul")
    if data["billet_id"].isna().any() or data["billet_id"].duplicated().any():
        raise ValueError("Les identifiants de billets doivent être uniques")
    if data["evenement_id"].isna().any():
        raise ValueError("Identifiant événement manquant")
    if (
        scores.ndim != 1
        or len(scores) != len(data)
        or not np.isfinite(scores).all()
        or ((scores < 0) | (scores > 1)).any()
    ):
        raise ValueError("Un score entre 0 et 1 est requis pour chaque billet")
    resultat = data[["billet_id", "evenement_id"]].copy()
    resultat["score_conso"] = scores
    resultat = resultat.sort_values(
        ["evenement_id", "score_conso", "billet_id"], ascending=[True, False, True]
    )
    resultat["rang_priorite"] = resultat.groupby("evenement_id").cumcount() + 1
    resultat["selectionne"] = resultat["rang_priorite"] <= limite
    return resultat


def evaluation_ciblage(test, scores, limite):
    """Évalue un quota par événement sur les seules étiquettes du test."""
    if len(test) == 0 or limite <= 0:
        raise ValueError("Le test doit contenir des billets et le quota être positif")
    if test["cible"].isna().any() or not test["cible"].isin([0, 1]).all():
        raise ValueError("Les cibles du test doivent être connues et binaires")
    rang = classer(test, scores, limite).merge(
        test[["billet_id", "cible"]], on="billet_id", validate="one_to_one"
    )
    modele = int(rang.loc[rang.selectionne, "cible"].sum())
    ordre = test.sort_values(["evenement_id", "billet_id"]).copy()
    ordre["rang"] = ordre.groupby("evenement_id").cumcount() + 1
    sans_modele = int(ordre.loc[ordre.rang <= limite, "cible"].sum())
    par_event = test.groupby("evenement_id")["cible"].agg(["size", "sum"])
    # Espérance exacte d'un tirage uniforme sans remise dans chaque événement.
    aleatoire = float(
        (
            np.minimum(par_event["size"], limite) * par_event["sum"] / par_event["size"]
        ).sum()
    )
    nombre = int(rang.selectionne.sum())
    return {
        "quota_par_evenement": limite,
        "selectionnes": nombre,
        "consommateurs_modele": modele,
        "consommateurs_sans_modele_ordre_id": sans_modele,
        "consommateurs_aleatoire_esperance": aleatoire,
        "precision_modele": modele / nombre,
        "precision_sans_modele": sans_modele / nombre,
        "precision_aleatoire_attendue": aleatoire / nombre,
    }


def diagnostiquer_scores(test, scores, limite):
    """Décrit les égalités, sans utiliser les cibles pour choisir le modèle."""
    if not isinstance(limite, int) or isinstance(limite, bool) or limite <= 0:
        raise ValueError("Le quota doit être un entier strictement positif")
    classement = classer(test, scores, limite)
    groupes = classement.groupby("evenement_id")
    eligibles = [groupe for _, groupe in groupes if len(groupe) > limite]
    egalites = sum(
        groupe.iloc[limite - 1]["score_conso"] == groupe.iloc[limite]["score_conso"]
        for groupe in eligibles
    )
    effectifs = classement["score_conso"].value_counts().sort_index()
    return {
        "quota": limite,
        "effectifs_par_score": {
            f"{score:.2f}": int(n) for score, n in effectifs.items()
        },
        "evenements_avec_choix": len(eligibles),
        "evenements_avec_egalite_a_la_frontiere": int(egalites),
    }


def main():
    data, audit = charger_et_verifier()
    etiquetes, train, test = preparer_jeux(data)
    k, _ = choisir_k(train)

    # Les résultats du test sont historiques et déjà connus ; ils ne doivent
    # pas servir à sélectionner une nouvelle configuration.
    modele = creer_modele(k).fit(train[VARIABLES], train.cible)
    scores_test = modele.predict_proba(test[VARIABLES])[
        :, list(modele.classes_).index(1)
    ]
    bilan = {
        "k": k,
        "ciblage_test_quota_3000": evaluation_ciblage(test, scores_test, 3000),
        "ciblage_test_quota_3_demonstration": evaluation_ciblage(test, scores_test, 3),
        "egalites_scores_test_quota_3": diagnostiquer_scores(test, scores_test, 3),
    }

    # Réentraînement sur toutes les cibles connues : ce classement illustre
    # l'usage, mais ne mesure pas la généralisation du modèle.
    final = creer_modele(k).fit(etiquetes[VARIABLES], etiquetes.cible)
    scores_tous = final.predict_proba(data[VARIABLES])[:, list(final.classes_).index(1)]
    classement = classer(data, scores_tous, 3000)
    if len(classement) != audit["billets_distincts"]:
        raise ValueError("Le nombre de billets classés est incohérent")
    if classement.groupby("evenement_id").selectionne.sum().max() > 3000:
        raise ValueError("Le quota est dépassé")

    sortie = RACINE / "resultats"
    sortie.mkdir(exist_ok=True)
    classement.to_csv(sortie / "q6_ciblage_bar.csv", index=False, encoding="utf-8-sig")
    classer(test, scores_test, 3).to_csv(
        sortie / "q6_classement_test_quota_3.csv", index=False, encoding="utf-8-sig"
    )
    (sortie / "q6_indicateurs.json").write_text(
        json.dumps(bilan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(bilan, ensure_ascii=False, indent=2))
    return bilan


if __name__ == "__main__":
    main()
