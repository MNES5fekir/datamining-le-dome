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


def charger_billets(verbose=True):
    bi = pd.read_csv(DOSSIER_DATA + "Dome_billets.csv")
    n_depart = len(bi)

    # 1) 120 billets apparaissent deux fois à l'identique (même identifiant).
    # Décision : ÉCARTER la copie, sinon ces spectateurs comptent double.
    bi = bi.drop_duplicates()

    # 2) L'âge 12 revient 36 fois, contre 3 à 7 fois pour 13, 14, 15 ou 16 ans,
    # et ces « enfants » dépensent plus au bar que les adultes, parfois 30 € en loge.
    # Décision : CORRIGER en valeur manquante, 12 est une valeur saisie par défaut.
    bi.loc[bi["age"] == 12, "age"] = np.nan

    # 3) Trois billets sont payés 0 € : ce sont sûrement des invitations.
    # Décision : SIGNALER (colonne invitation) et mettre le prix en manquant,
    # pour ne pas faire baisser les moyennes de prix.
    bi["invitation"] = bi["prix_paye_eur"] == 0
    bi.loc[bi["invitation"], "prix_paye_eur"] = np.nan

    # 4) conso_bar_eur manque pour 14 billets.
    # Décision : SIGNALER et laisser manquant : ne pas savoir n'est pas 0 €.

    # 5) arrivee_min_avant est négatif pour 30 billets (jusqu'à 20 min de retard).
    # Décision : GARDER, ce sont des retardataires, c'est plausible.

    if verbose:
        print("Billets :", n_depart, "lignes ->", len(bi), "après doublons")
        print("  âges manquants (dont âge 12) :", bi["age"].isna().sum())
        print("  invitations à 0 €            :", bi["invitation"].sum())
        print("  conso bar manquante          :", bi["conso_bar_eur"].isna().sum())
    return bi


def controle_jour_date(ev):
    """Part des événements dont jour_semaine correspond à la date."""
    accord = (ev["jour_semaine"] == ev["jour_date"]).mean()
    print(f"jour_semaine cohérent avec la date : {accord:.1%} des événements")
    return accord


if __name__ == "__main__":
    ev = charger_evenements()
    controle_jour_date(ev)
    charger_billets()
