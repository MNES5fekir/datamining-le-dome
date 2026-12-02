"""
Outils pour la prévision des ventes (question 3), écrits pour être réutilisés
par les questions suivantes qui travaillent sur les ventes (prix, erreurs par
genre). On les garde à un seul endroit pour que toutes ces questions utilisent
exactement les mêmes événements et la même façon de mesurer l'erreur.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from nettoyage import charger_evenements

# Ce qui est connu TROIS MOIS avant la date : l'artiste (notoriété), le genre,
# le jour, la configuration de salle (capacité) et le prix affiché.
# billets_vendus est la réponse : elle n'existe pas encore à ce moment-là.
NB_REPETITIONS = 20   # nombre de fois où l'on refait la validation croisée


def evenements_modelisables():
    """Les 92 événements où les ventes et la notoriété sont connues."""
    ev = charger_evenements(verbose=False)
    ev = ev.dropna(subset=["billets_vendus", "notoriete_artiste"]).reset_index(drop=True)
    # Deux colonnes 0/1 construites à la main plutôt qu'avec get_dummies sur
    # toutes les modalités : avec 92 lignes, chaque colonne en plus coûte cher
    # (voir Q3 : les 6 jours en colonnes font moins bien que le seul samedi).
    ev["samedi"] = (ev["jour_semaine"] == "sam").astype(int)
    ev["rap"] = (ev["genre"] == "rap").astype(int)
    return ev


def tableau_X(ev, colonnes):
    """Colonnes explicatives ; les colonnes texte passent en 0/1."""
    return pd.get_dummies(ev[colonnes], drop_first=True, dtype=int)


def predictions_hors_echantillon(ev, colonnes, modele=None, cible="billets",
                                 n_repetitions=NB_REPETITIONS):
    """
    Pour chaque événement, la prévision faite par un modèle qui ne l'a PAS vu.

    On refait n_repetitions fois une validation croisée à 5 paquets avec un
    tirage différent. Chaque événement reçoit donc une prévision par tour ;
    on renvoie le tableau (tours x événements).

    cible="billets" : on prédit directement le nombre de billets.
    cible="taux"    : on prédit le taux de remplissage, puis on le multiplie
                      par la capacité (le modèle de la question 1).
    """
    if modele is None:
        modele = LinearRegression()
    X = tableau_X(ev, colonnes)
    y = ev["billets_vendus"] if cible == "billets" else ev["taux_remplissage"]
    toutes = np.zeros((n_repetitions, len(ev)))
    for tour in range(n_repetitions):
        cv = KFold(n_splits=5, shuffle=True, random_state=tour)
        for idx_app, idx_test in cv.split(X):
            modele.fit(X.iloc[idx_app], y.iloc[idx_app])
            toutes[tour, idx_test] = modele.predict(X.iloc[idx_test])
    if cible == "taux":
        toutes = toutes * ev["capacite"].values
    # On ne peut pas vendre plus de billets que de places : on plafonne.
    return np.minimum(toutes, ev["capacite"].values)


def scores(vrai, predit):
    """MAE et RMSE en billets, R² : les trois mesures du cours pour un nombre."""
    erreur = vrai - predit
    mae = np.mean(np.abs(erreur))
    rmse = np.sqrt(np.mean(erreur ** 2))
    r2 = 1 - np.sum(erreur ** 2) / np.sum((vrai - vrai.mean()) ** 2)
    return mae, rmse, r2


def scores_par_tour(ev, predictions):
    """Un jeu de scores par répétition -> on annonce moyenne ± écart-type."""
    y = ev["billets_vendus"].values
    return pd.DataFrame([scores(y, p) for p in predictions], columns=["MAE", "RMSE", "R2"])
