"""Q9 — Concentrations dans la salle, entrées saturées, comportements atypiques (responsable : P1).

Fonctions à écrire par P1. Chaque fonction doit pouvoir être expliquée ligne par ligne.
Notebook : notebooks/09_salle_arrivees.ipynb
Travail réalisé par sybel ashley.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# Variables qui décrivent où et quand un spectateur se place et arrive.
# Exclu volontairement : prix, âge, bar, revient_saison_suivante (ils décrivent le
# spectateur, pas son comportement dans la salle ; Q7-Q8 les traitent déjà).
VARIABLES_ATYPIQUES = [
    "x_salle_m",
    "y_salle_m",
    "arrivee_min_avant",
    "achat_jours_avant",
]


def arrivees_par_zone(bi, pas_minutes=10):
    """Répartition des arrivées par zone et par tranche de `pas_minutes` avant le début.

    Une tranche est repérée par sa borne basse : 30 veut dire « entre 30 et 40 minutes
    avant le début ». Un nombre négatif correspond à une arrivée après le début (retardataire).

    Renvoie : tableau zone x tranche -> part des spectateurs (la somme de tout le tableau fait 1),
    pour repérer les pics : une case élevée = beaucoup de spectateurs au même moment, au même endroit.
    """
    d = bi.assign(tranche=np.floor(bi["arrivee_min_avant"] / pas_minutes) * pas_minutes)
    return pd.crosstab(d["zone"], d["tranche"], normalize="all")


def distances_k_voisins(bi, k):
    """Distance de chaque billet à son k-ième voisin le plus proche, triée par ordre croissant.

    Sert à choisir `eps` pour DBSCAN : on cherche le « coude » de la courbe, là où les
    distances grimpent brutalement. Les billets isolés sont ceux qui ont une grande distance.

    Renvoie : tableau NumPy des distances, de la plus petite à la plus grande.
    """
    X = StandardScaler().fit_transform(bi[VARIABLES_ATYPIQUES])
    voisins = NearestNeighbors(n_neighbors=k).fit(X)
    distances, _ = voisins.kneighbors(X)
    return np.sort(distances[:, -1])


def detecter_atypiques(bi, eps, min_samples):
    """DBSCAN sur des variables standardisées (position, arrivée, délai d'achat).

    Les points étiquetés -1 par DBSCAN sont les comportements atypiques.
    `eps` et `min_samples` sont à choisir et à justifier (graphique des k plus proches voisins).

    Renvoie : étiquette de groupe de chaque billet (-1 = atypique).
    """
    X = StandardScaler().fit_transform(bi[VARIABLES_ATYPIQUES])
    etiquettes = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    return pd.Series(etiquettes, index=bi.index, name="groupe")


def decrire_atypiques(bi, etiquettes):
    """Combien de billets atypiques, en quoi ils diffèrent des autres (moyennes comparées).

    Renvoie : tableau à deux lignes (« atypiques », « autres ») avec l'effectif, sa part
    et les moyennes des variables utiles pour expliquer la différence.
    """
    d = bi.assign(atypique=(etiquettes == -1))
    profil = d.groupby("atypique").agg(
        effectif=("atypique", "size"),
        arrivee_min_avant=("arrivee_min_avant", "mean"),
        achat_jours_avant=("achat_jours_avant", "mean"),
        x_salle_m=("x_salle_m", "mean"),
        y_salle_m=("y_salle_m", "mean"),
        distance_centre_m=("distance_centre_m", "mean"),
        prix_paye_eur=("prix_paye_eur", "mean"),
    )
    profil["part"] = profil["effectif"] / profil["effectif"].sum()
    profil.index = profil.index.map({True: "atypiques", False: "autres"})
    return profil.reindex(["atypiques", "autres"])
