"""
Chargement et nettoyage des fichiers du Dôme.

Chaque décision est écrite en commentaire, en une phrase,
comme le demande la consigne (corriger, écarter ou signaler).
"""
import numpy as np
import pandas as pd

DOSSIER_DATA = "data/"


def charger_evenements(verbose=True):
    ev = pd.read_csv(DOSSIER_DATA + "Dome_evenements.csv")
    n_depart = len(ev)

    # 1) Doublons : EV331 et EV340 apparaissent deux fois à l'identique.
    # Décision : ÉCARTER la copie, sinon ces deux événements comptent double.
    ev = ev.drop_duplicates()

    # 2) billets_vendus = 0 pour EV303, EV355 et EV374, alors que le fichier
    # billets contient des billets vendus pour ces trois soirées.
    # Décision : CORRIGER en valeur manquante (NaN), car 0 est impossible ici.
    ev.loc[ev["billets_vendus"] == 0, "billets_vendus"] = np.nan

    # 3) notoriete_artiste manquante pour EV303 et EV362.
    # Décision : SIGNALER, et écarter ces lignes seulement dans les analyses
    # qui utilisent la notoriété (on n'invente pas une notoriété).

    # 4) notoriete_artiste vaut exactement 100 pour 9 événements :
    # l'échelle semble plafonnée à 100.
    # Décision : SIGNALER et garder, l'effet de la notoriété en haut de
    # l'échelle est donc probablement sous-estimé.

    # 5) prix_moyen_eur bloqué vers 18 € pour EV316, EV320 et EV329, alors que
    # des billets y sont payés jusqu'à 3 fois plus cher.
    # Décision : SIGNALER et garder (valeur plancher probable), à surveiller
    # dans les questions sur le prix.

    # 6) jour_semaine ne correspond pas au jour réel de la colonne date
    # pour la grande majorité des événements (voir controle_jour_date).
    # Décision : SIGNALER ; on ne sait pas laquelle des deux colonnes est
    # fausse, donc on teste les deux versions du jour dans la question 1.
    jours = {0: "lun", 1: "mar", 2: "mer", 3: "jeu", 4: "ven", 5: "sam", 6: "dim"}
    ev["date"] = pd.to_datetime(ev["date"])
    ev["jour_date"] = ev["date"].dt.dayofweek.map(jours)

    # Variable cible du remplissage : part de la salle vendue (entre 0 et 1).
    # On divise par la capacité car les salles n'ont pas la même taille.
    ev["taux_remplissage"] = ev["billets_vendus"] / ev["capacite"]

    if verbose:
        print("Événements :", n_depart, "lignes ->", len(ev), "après doublons")
        print("  billets_vendus manquants :", ev["billets_vendus"].isna().sum())
        print("  notoriété manquante      :", ev["notoriete_artiste"].isna().sum())
        print("  notoriété à 100          :", (ev["notoriete_artiste"] == 100).sum())
    return ev


def controle_jour_date(ev):
    """Part des événements dont jour_semaine correspond à la date."""
    accord = (ev["jour_semaine"] == ev["jour_date"]).mean()
    print(f"jour_semaine cohérent avec la date : {accord:.1%} des événements")
    return accord


if __name__ == "__main__":
    ev = charger_evenements()
    controle_jour_date(ev)
