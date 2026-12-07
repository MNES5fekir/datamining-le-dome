# Outils communs aux questions 3 et 4
# Les deux questions utilisent les memes soirees
# Elles mesurent aussi l erreur de la meme facon

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from nettoyage import charger_evenements

# On refait la validation croisee 20 fois
NB_TOURS = 20


def evenements_modelisables():
    # On garde les 92 soirees avec des ventes et une notoriete connues
    df = charger_evenements(verbose=False)
    df = df.dropna(subset=["billets_vendus", "notoriete_artiste"]).reset_index(drop=True)
    # Une colonne samedi oui ou non
    df["samedi"] = (df["jour_semaine"] == "sam").astype(int)
    # Une colonne rap oui ou non pour la question 4
    df["rap"] = (df["genre"] == "rap").astype(int)
    return df


def prevision_hors_echantillon(df, colonnes, modele, cible="billets", nb_tours=NB_TOURS):
    # Chaque soiree est predite par un modele qui ne l a pas vue
    # On fait une validation croisee en 5 paquets
    # On la refait nb_tours fois avec un decoupage different
    # Le resultat a une ligne par tour et une colonne par soiree

    # Les colonnes texte passent en colonnes de 0 et de 1
    X = pd.get_dummies(df[colonnes], drop_first=True, dtype=int)

    # On predit les billets ou le taux de remplissage
    if cible == "taux":
        y = df["taux_remplissage"]
    else:
        y = df["billets_vendus"]

    previsions = np.zeros((nb_tours, len(df)))
    for tour in range(nb_tours):
        cv = KFold(5, shuffle=True, random_state=tour)
        for idx_train, idx_test in cv.split(X):
            if modele == "moyenne":
                # Le modele de reference donne la moyenne des soirees vues
                previsions[tour, idx_test] = y.iloc[idx_train].mean()
            else:
                # On apprend sur 4 paquets et on predit le cinquieme
                modele.fit(X.iloc[idx_train], y.iloc[idx_train])
                previsions[tour, idx_test] = modele.predict(X.iloc[idx_test])

    # Un taux devient un nombre de billets
    if cible == "taux":
        previsions = previsions * df["capacite"].values

    # On ne vend pas plus de billets que de places
    return np.minimum(previsions, df["capacite"].values)


def scores_par_tour(df, previsions):
    # On calcule MAE RMSE et R2 pour chaque tour
    # Ce sont les mesures du cours pour predire un nombre
    y = df["billets_vendus"].values
    lignes = []
    for p in previsions:
        erreur = y - p
        mae = np.mean(np.abs(erreur))
        rmse = np.mean(erreur ** 2) ** 0.5
        r2 = 1 - np.sum(erreur ** 2) / np.sum((y - y.mean()) ** 2)
        lignes.append([mae, rmse, r2])
    return pd.DataFrame(lignes, columns=["MAE", "RMSE", "R2"])
